import assert from 'node:assert/strict';
import { test } from 'node:test';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { chmod, mkdir, mkdtemp, readdir, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises';
import { statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { createHarnessServer, isLoopbackHostHeader, isLoopbackRemoteAddress, isStrictLoopbackIP } from '../src/server.js';
import { PlannerService } from '../src/service.js';
import { DemoAdapter } from '../src/adapters/demo.js';
import { PiAdapter } from '../src/adapters/pi.js';
import { packageInstalled } from '../src/adapters/common.js';
import {
  assertNoSecretInPayload,
  atomicWriteSecretFile,
  classifyProbeError,
  containsSecret,
  createSafeLLMFetch,
  defaultLLMConfigPath,
  ensureSafeParentDirectory,
  isPathInsideRoot,
  LLMConfigStore,
  maskApiKey,
  normalizeLLMEndpoint,
  parseLLMConfigUpdate,
  readPersistedLLMConfig,
  resolvePathThroughExistingAncestor,
  sanitizeLLMError,
  validateApiKey,
  validateBaseUrl,
  validateModel,
} from '../src/llm-config.js';
import type { WindowsAclRunner } from '../src/llm-config.js';
import type { PlanRequest } from '../src/types.js';

function sseFrames(chunks: unknown[]): string {
  return chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n';
}

async function withMockOpenAIServer(
  handler: (reqBody: any, authHeader: string | undefined, turn: number) => { status?: number; body: string; contentType?: string; headers?: Record<string, string> },
  fn: (baseUrl: string, receivedAuth: string[]) => Promise<void>,
): Promise<void> {
  let turn = 0;
  const receivedAuth: string[] = [];
  const server = createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.once('end', () => {
      turn++;
      if (req.headers.authorization) receivedAuth.push(req.headers.authorization);
      let parsed: any = {};
      try { parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { /* ignore */ }
      const reply = handler(parsed, req.headers.authorization, turn);
      res.writeHead(reply.status ?? 200, { 'Content-Type': reply.contentType ?? 'text/event-stream', ...(reply.headers ?? {}) });
      res.end(reply.body);
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const addr = server.address();
  assert(addr && typeof addr !== 'string');
  try {
    await fn(`http://127.0.0.1:${addr.port}/v1`, receivedAuth);
  } finally {
    await new Promise<void>((resolveDone, reject) => server.close(err => (err ? reject(err) : resolveDone())));
  }
}

test('defaultLLMConfigPath ignores relative XDG/LOCALAPPDATA and never lands inside repo or Vite root', () => {
  const winRepo = 'C:\\work\\PhotonPilot';
  const winPath = defaultLLMConfigPath({ LOCALAPPDATA: 'C:\\Users\\Demo\\AppData\\Local' }, 'win32', [winRepo]);
  assert.equal(winPath, 'C:\\Users\\Demo\\AppData\\Local\\PhotonPilot\\llm-config.json');
  assert(!isPathInsideRoot(winPath, winRepo, 'win32'));

  // Relative XDG_CONFIG_HOME is ignored per XDG spec
  const linuxRepo = '/workspace/PhotonPilot';
  const linuxWeb = '/workspace/PhotonPilot/apps/web';
  const relXdg = defaultLLMConfigPath({ XDG_CONFIG_HOME: '.data/xdg' }, 'linux', [linuxRepo, linuxWeb]);
  assert(!relXdg.includes('.data'));
  assert(!isPathInsideRoot(relXdg, linuxRepo, 'linux'));

  const relDotXdg = defaultLLMConfigPath({ XDG_CONFIG_HOME: './local-config' }, 'linux', [linuxRepo, linuxWeb]);
  assert(!relDotXdg.includes('local-config'));
  assert(!isPathInsideRoot(relDotXdg, linuxRepo, 'linux'));

  // XDG_CONFIG_HOME pointing inside repo root or apps/web is rejected and falls back outside workspace roots
  const repoXdg = defaultLLMConfigPath({ XDG_CONFIG_HOME: '/workspace/PhotonPilot/.data' }, 'linux', [linuxRepo, linuxWeb]);
  assert(!isPathInsideRoot(repoXdg, linuxRepo, 'linux'));
  assert(!isPathInsideRoot(repoXdg, linuxWeb, 'linux'));

  const webXdg = defaultLLMConfigPath({ XDG_CONFIG_HOME: linuxWeb }, 'linux', [linuxRepo, linuxWeb]);
  assert(!isPathInsideRoot(webXdg, linuxWeb, 'linux'));
  assert(!isPathInsideRoot(webXdg, linuxRepo, 'linux'));

  // Valid absolute XDG_CONFIG_HOME outside workspace is honored
  const validXdg = defaultLLMConfigPath({ XDG_CONFIG_HOME: '/opt/photonpilot-xdg' }, 'linux', [linuxRepo, linuxWeb]);
  assert.equal(validXdg, '/opt/photonpilot-xdg/photonpilot/llm-config.json');

  // In-repo subdir starting with ".." (e.g. "..config") MUST be treated as inside the repo, never escaped
  assert.equal(isPathInsideRoot('/workspace/PhotonPilot/..config/photonpilot/llm-config.json', linuxRepo, 'linux'), true);
  assert.equal(isPathInsideRoot('C:\\work\\PhotonPilot\\..config\\PhotonPilot\\llm-config.json', winRepo, 'win32'), true);
  assert.equal(isPathInsideRoot('/workspace/other/llm-config.json', linuxRepo, 'linux'), false);
  const dotdotXdg = defaultLLMConfigPath({ XDG_CONFIG_HOME: '/workspace/PhotonPilot/..config' }, 'linux', [linuxRepo, linuxWeb]);
  assert(!isPathInsideRoot(dotdotXdg, linuxRepo, 'linux'));
});

test('ensureSafeParentDirectory rejects concurrent broad-mode or symlink creation after ENOENT without calling chmod', async () => {
  for (const racedStat of [
    { isSymbolicLink: () => false, isDirectory: () => true, uid: 1000, mode: 0o040775 },
    { isSymbolicLink: () => false, isDirectory: () => true, uid: 1000, mode: 0o041777 },
    { isSymbolicLink: () => true, isDirectory: () => false, uid: 1000, mode: 0o120777 },
  ]) {
    let lstatCalls = 0;
    let mkdirCalls = 0;
    await assert.rejects(
      ensureSafeParentDirectory('/tmp/raced-parent', 'linux', {
        getuid: () => 1000,
        lstat: (async () => {
          lstatCalls++;
          if (lstatCalls === 1) throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
          return racedStat as any;
        }) as any,
        mkdir: (async () => {
          mkdirCalls++;
          return undefined;
        }) as any,
      }),
      (err: any) => err.code === 'INSECURE_CONFIG_DIRECTORY' && err.status === 500,
    );
    assert.equal(lstatCalls, 2);
    assert.equal(mkdirCalls, 1);
  }
});

test('URL, protocol, model and key validation enforces query/fragment ban, control chars before trim, min key length, Unicode/byte limits and SSRF policy', () => {
  assert.equal(validateBaseUrl('https://api.openai.com/v1'), 'https://api.openai.com/v1');
  assert.equal(validateBaseUrl('http://127.0.0.1:11434/v1'), 'http://127.0.0.1:11434/v1');
  assert.equal(validateBaseUrl('http://localhost:8000/v1'), 'http://localhost:8000/v1');
  assert.equal(validateBaseUrl('http://[::1]:11434/v1'), 'http://[::1]:11434/v1');

  for (const bad of [
    '',
    'ftp://example.com/v1',
    'file:///etc/passwd',
    'https://user:pass@api.example.com/v1',
    'https://user@api.example.com/v1',
    'https://@api.example.com/v1',
    'https://api.example.com/v1\r\nX-Injected: 1',
    '\u0085https://api.example.com/v1',
    'https://api.example.com/v1\u0085',
    'https://api.example.com/v 1',
    'https://api.example.com/v1?api_key=sk-secret',
    'https://api.example.com/v1?',
    'https://api.example.com/v1#token=sk-secret',
    'https://api.example.com/v1#',
    'https://api.example.com/' + 'a'.repeat(2040),
    'not-a-url',
  ]) {
    assert.throws(() => validateBaseUrl(bad), /base_url/);
  }

  // Cloud metadata, link-local, unspecified, non-HTTP ports, and private nets (default off)
  for (const blocked of [
    'http://169.254.169.254/latest/meta-data',
    'http://169.254.170.2/v2/credentials',
    'http://[fd00:ec2::254]/latest/meta-data',
    'http://[fe80::1]/v1',
    'http://0.0.0.0:8080/v1',
    'http://[::]:8080/v1',
    'http://metadata.google.internal/computeMetadata/v1',
    'http://100.100.100.200/latest/meta-data',
    'http://[::ffff:169.254.169.254]/v1',
    'http://10.0.0.5:8000/v1',
    'http://172.16.0.10:8000/v1',
    'http://192.168.1.50:11434/v1',
    'http://[fc00::1]:8000/v1',
    'https://api.example.com:22/v1',
    'https://api.example.com:6379/v1',
  ]) {
    assert.throws(() => validateBaseUrl(blocked), (err: any) => err.code === 'BLOCKED_LLM_TARGET');
  }

  // Explicit opt-in allows RFC1918 / ULA private hosts, while STILL blocking cloud metadata & link-local
  assert.equal(validateBaseUrl('http://192.168.1.50:11434/v1', { allowPrivate: true }), 'http://192.168.1.50:11434/v1');
  assert.equal(validateBaseUrl('http://10.1.2.3:8000/v1', { allowPrivate: true }), 'http://10.1.2.3:8000/v1');
  assert.equal(validateBaseUrl('http://[fc00::1]:8000/v1', { allowPrivate: true }), 'http://[fc00::1]:8000/v1');
  for (const alwaysBlocked of [
    'http://169.254.169.254/latest/meta-data',
    'http://[fd00:ec2::254]/latest/meta-data',
    'http://[fe80::1]/v1',
    'http://0.0.0.0:8080/v1',
    'http://metadata.google.internal/v1',
  ]) {
    assert.throws(() => validateBaseUrl(alwaysBlocked, { allowPrivate: true }), (err: any) => err.code === 'BLOCKED_LLM_TARGET');
  }

  // Unified Unicode code-point, UTF-8 byte, min API key length (4), and raw-input control char validation
  assert.equal(validateModel('模型-v2'), '模型-v2');
  assert.throws(() => validateModel('a'.repeat(257)), /model/);
  assert.throws(() => validateModel('光'.repeat(342)), /model/);
  assert.throws(() => validateModel('\u0085model'), /model/);
  assert.throws(() => validateModel('bad\u009fmodel'), /model/);
  assert.equal(validateApiKey('sk-1'), 'sk-1');
  assert.throws(() => validateApiKey('abc'), /api_key/);
  assert.throws(() => validateApiKey('k'), /api_key/);
  assert.throws(() => validateApiKey('\u0085sk-valid-key'), /api_key/);
  assert.throws(() => validateApiKey('sk-\u007f-bad'), /api_key/);
  assert.throws(() => validateApiKey('sk-\u0085-bad'), /api_key/);
  assert.throws(() => validateApiKey('k'.repeat(4097)), /api_key/);

  assert.throws(
    () => parseLLMConfigUpdate({ base_url: 'https://api.example.com/v1', protocol: 'unknown-proto', model: 'm' }),
    /protocol/,
  );
  assert.throws(
    () => parseLLMConfigUpdate({ base_url: 'https://api.example.com/v1', model: 'bad\nmodel' }),
    /model/,
  );
  assert.throws(
    () => parseLLMConfigUpdate({ base_url: 'https://api.example.com/v1', model: 'm', api_key: 'sk-key', clear_api_key: true }),
    /simultaneously/,
  );
  assert.throws(
    () => parseLLMConfigUpdate({ base_url: 'https://api.example.com/v1', model: 'm', extra: 1 }),
    /Unsupported/,
  );
  assert.equal(maskApiKey(''), '');
  assert.equal(maskApiKey('short'), '***');
  assert.equal(maskApiKey('sk-proj-abcdef1234'), 'sk-***1234');
});

test('LLMConfigStore binds saved credentials to normalized endpoint and blocks cross-endpoint key reuse on update and test', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-cfg-'));
  const secretPath = join(dir, 'nested', 'llm-config.json');
  const fakeKey = 'sk-test-persist-secret-9876';
  try {
    const store1 = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    assert.deepEqual(store1.summary(), {
      configured: false,
      source: 'none',
      base_url: '',
      protocol: 'openai-completions',
      model: '',
      has_api_key: false,
      api_key_masked: '',
    });

    const saved = await store1.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'openai-completions',
      model: 'gpt-4o-mini',
      api_key: fakeKey,
    });
    assert.equal(saved.configured, true);
    assert.equal(saved.source, 'file');
    assert.equal(saved.has_api_key, true);
    assert.equal(saved.api_key_masked, 'sk-***9876');
    assert(!JSON.stringify(saved).includes(fakeKey));

    if (process.platform !== 'win32') {
      const mode = (await stat(secretPath)).mode & 0o777;
      assert.equal(mode, 0o600);
      const dirMode = (await stat(dirname(secretPath))).mode & 0o777;
      assert.equal(dirMode, 0o700);
    }

    const store2 = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    assert.equal(store2.summary().configured, true);
    assert.equal(store2.summary().model, 'gpt-4o-mini');
    const resolved2 = store2.resolve();
    assert.equal(resolved2.mode, 'custom');
    assert.equal(resolved2.apiKey, fakeKey);

    assert.equal(
      normalizeLLMEndpoint('https://relay.example.invalid/v1', 'openai-completions'),
      normalizeLLMEndpoint('HTTPS://RELAY.EXAMPLE.INVALID:443/v1/', 'openai-completions'),
    );
    const sameEndpointUpdate = await store2.update({
      base_url: 'https://relay.example.invalid/v1/',
      protocol: 'openai-completions',
      model: 'gpt-4.1-mini',
      api_key: '',
    });
    assert.equal(sameEndpointUpdate.configured, true);
    assert.equal(sameEndpointUpdate.model, 'gpt-4.1-mini');
    assert.equal(sameEndpointUpdate.api_key_masked, 'sk-***9876');

    await assert.rejects(
      store2.update({
        base_url: 'https://attacker.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'gpt-4.1-mini',
        api_key: '',
      }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );

    await assert.rejects(
      store2.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'anthropic-messages',
        model: 'claude-sonnet-4-5',
        api_key: '',
      }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );

    assert.throws(
      () => store2.resolveTestTarget({ base_url: 'https://attacker.example.invalid/v1', protocol: 'openai-completions', model: 'gpt-4.1-mini' }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );
    assert.throws(
      () => store2.resolveTestTarget({ base_url: 'https://relay.example.invalid/v1', protocol: 'anthropic-messages', model: 'claude-sonnet-4-5' }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );
    const sameTestTarget = store2.resolveTestTarget({ base_url: 'https://relay.example.invalid/v1', protocol: 'openai-completions', model: 'gpt-4.1-mini' });
    assert.equal(sameTestTarget.apiKey, fakeKey);

    const cleared = await store2.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'anthropic-messages',
      model: 'claude-sonnet-4-5',
      clear_api_key: true,
    });
    assert.equal(cleared.configured, false);
    assert.equal(cleared.has_api_key, false);
    assert.equal(cleared.api_key_masked, '');
    assert.equal(store2.resolve().mode, 'none');

    const rawFile = await readFile(secretPath, 'utf8');
    assert(!rawFile.includes(fakeKey));
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('resolvePathThroughExistingAncestor resolves multi-level nonexistent tails cleanly on current platform', async () => {
  const baseDir = await mkdtemp(join(tmpdir(), 'photonpilot-ancestor-'));
  try {
    const deepNonexistent = join(baseDir, 'not-created-a', 'not-created-b', 'llm-config.json');
    const resolved = resolvePathThroughExistingAncestor(deepNonexistent);
    assert(isPathInsideRoot(resolved, baseDir));
    assert(resolved.endsWith(join('not-created-a', 'not-created-b', 'llm-config.json')));
  } finally {
    await rm(baseDir, { recursive: true, force: true });
  }
});

test('POSIX dedicated 0700 subdir creation, refusal to chmod existing 0775/01777 dirs, symlink XDG ancestor escape, and insecure file rejection', { skip: process.platform === 'win32' }, async () => {
  const baseDir = await mkdtemp(join(tmpdir(), 'photonpilot-posix-acl-'));
  try {
    // 1. Non-existent dedicated subdirectory is created as 0700 with 0600 file
    const dedicatedDir = join(baseDir, 'dedicated-new');
    const secretPath = join(dedicatedDir, 'llm-config.json');
    const store = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    await store.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'openai-completions',
      model: 'gpt-4o-mini',
      api_key: 'sk-posix-dedicated-1234',
    });
    assert.equal((await stat(dedicatedDir)).mode & 0o7777, 0o700);
    assert.equal((await stat(secretPath)).mode & 0o7777, 0o600);

    // 2. Pre-existing 0775 broad parent directory MUST be rejected without chmod or leftover temp files
    const looseDir = join(baseDir, 'shared-0775');
    await mkdir(looseDir, { mode: 0o775 });
    await chmod(looseDir, 0o775);
    assert.equal((await stat(looseDir)).mode & 0o7777, 0o775);
    const looseStore = new LLMConfigStore({ PI_LLM_CONFIG_PATH: join(looseDir, 'llm-config.json') });
    await assert.rejects(
      looseStore.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'gpt-4o-mini',
        api_key: 'sk-should-reject-1234',
      }),
      (err: any) => err.code === 'INSECURE_CONFIG_DIRECTORY' && err.status === 500,
    );
    assert.equal((await stat(looseDir)).mode & 0o7777, 0o775);
    assert.deepEqual(await readdir(looseDir), []);

    // 3. Pre-existing 01777 sticky shared directory (e.g. /tmp) MUST be rejected without chmod or temp files
    const stickyDir = join(baseDir, 'shared-1777');
    await mkdir(stickyDir, { mode: 0o777 });
    await chmod(stickyDir, 0o1777);
    assert.equal((await stat(stickyDir)).mode & 0o7777, 0o1777);
    const stickyStore = new LLMConfigStore({ PI_LLM_CONFIG_PATH: join(stickyDir, 'llm-config.json') });
    await assert.rejects(
      stickyStore.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'gpt-4o-mini',
        api_key: 'sk-should-reject-1777',
      }),
      (err: any) => err.code === 'INSECURE_CONFIG_DIRECTORY' && err.status === 500,
    );
    assert.equal((await stat(stickyDir)).mode & 0o7777, 0o1777);
    assert.deepEqual(await readdir(stickyDir), []);

    // 4. Existing config file with 0644 permissions is refused on read
    await chmod(secretPath, 0o644);
    assert.throws(
      () => readPersistedLLMConfig(secretPath),
      (err: any) => err.code === 'INSECURE_CONFIG_FILE',
    );
    const insecureStore = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    assert.equal(insecureStore.resolve().mode, 'none');
    assert.throws(() => insecureStore.summary(), (err: any) => err.code === 'INSECURE_CONFIG_FILE');

    // 5. Symlink config file is refused on both read and write
    const realTarget = join(baseDir, 'real-target.json');
    await writeFile(realTarget, '{}', { mode: 0o600 });
    const symlinkFile = join(dedicatedDir, 'symlink-config.json');
    await symlink(realTarget, symlinkFile);
    assert.throws(
      () => readPersistedLLMConfig(symlinkFile),
      (err: any) => err.code === 'INSECURE_CONFIG_FILE',
    );
    const symStore = new LLMConfigStore({ PI_LLM_CONFIG_PATH: symlinkFile });
    await assert.rejects(
      symStore.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'gpt-4o-mini',
        api_key: 'sk-symlink-blocked-1234',
      }),
      (err: any) => err.code === 'CONFIG_PERSIST_FAILED',
    );

    // 6. Symlink parent directory is refused on write
    const realDir = join(baseDir, 'real-dir');
    await mkdir(realDir, { mode: 0o700 });
    const symlinkDir = join(baseDir, 'symlink-dir');
    await symlink(realDir, symlinkDir);
    const symDirStore = new LLMConfigStore({ PI_LLM_CONFIG_PATH: join(symlinkDir, 'llm-config.json') });
    await assert.rejects(
      symDirStore.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'gpt-4o-mini',
        api_key: 'sk-symlink-dir-1234',
      }),
      (err: any) => err.code === 'INSECURE_CONFIG_DIRECTORY',
    );

    // 7. Symlinked XDG_CONFIG_HOME pointing into repo/Vite root before photonpilot/ exists is rejected consistently
    const fakeRepo = join(baseDir, 'fake-repo');
    const fakeWeb = join(fakeRepo, 'apps', 'web');
    await mkdir(fakeWeb, { recursive: true, mode: 0o700 });
    const xdgSymlink = join(baseDir, 'xdg-link');
    await symlink(fakeWeb, xdgSymlink);

    const beforeSubdir = defaultLLMConfigPath({ XDG_CONFIG_HOME: xdgSymlink }, process.platform, [fakeRepo, fakeWeb]);
    assert(!isPathInsideRoot(beforeSubdir, fakeRepo));
    assert(!isPathInsideRoot(beforeSubdir, fakeWeb));

    await assert.rejects(
      atomicWriteSecretFile(
        join(xdgSymlink, 'photonpilot', 'llm-config.json'),
        {
          version: 1,
          base_url: 'https://relay.example.invalid/v1',
          protocol: 'openai-completions',
          model: 'gpt-4o-mini',
          api_key: 'sk-must-not-enter-repo',
          updated_at: new Date().toISOString(),
        },
        undefined,
        [fakeRepo, fakeWeb],
      ),
      (err: any) => err.code === 'INSECURE_CONFIG_DIRECTORY',
    );

    // Creating photonpilot/ inside fakeWeb keeps defaultLLMConfigPath identical to first-run selection
    await mkdir(join(fakeWeb, 'photonpilot'), { mode: 0o700 });
    const afterSubdir = defaultLLMConfigPath({ XDG_CONFIG_HOME: xdgSymlink }, process.platform, [fakeRepo, fakeWeb]);
    assert.equal(afterSubdir, beforeSubdir);
  } finally {
    await rm(baseDir, { recursive: true, force: true });
  }
});

test('custom env same-endpoint first blank save rejects instead of shadowing env with a keyless file', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-env-'));
  const secretPath = join(dir, 'llm-config.json');
  try {
    const store = new LLMConfigStore({
      ENABLE_PI: '1',
      PI_BASE_URL: 'https://custom.example.invalid/v1',
      PI_API_PROTOCOL: 'openai-responses',
      PI_MODEL: 'custom-model-1',
      PI_API_KEY: 'sk-env-custom-key-4321',
      PI_LLM_CONFIG_PATH: secretPath,
    });
    assert.equal(store.summary().source, 'env');
    assert.equal(store.summary().configured, true);

    await assert.rejects(
      store.update({
        base_url: 'https://custom.example.invalid/v1',
        protocol: 'openai-responses',
        model: 'custom-model-2',
        api_key: '',
      }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_PERSIST' && err.status === 400,
    );
    assert.equal(store.summary().source, 'env');
    assert.equal(store.summary().configured, true);
    assert.equal(store.resolve().mode, 'custom');
    assert.deepEqual(await readdir(dir), []);

    await assert.rejects(
      store.update({
        base_url: 'https://other.example.invalid/v1',
        protocol: 'openai-responses',
        model: 'custom-model-2',
        api_key: '',
      }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );
    assert.throws(
      () => store.resolveTestTarget({ base_url: 'https://other.example.invalid/v1', protocol: 'openai-responses', model: 'custom-model-2' }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );

    assert.equal(
      store.resolveTestTarget({ base_url: 'https://custom.example.invalid/v1/', protocol: 'openai-responses', model: 'custom-model-2' }).apiKey,
      'sk-env-custom-key-4321',
    );

    const saved = await store.update({
      base_url: 'https://custom.example.invalid/v1',
      protocol: 'openai-responses',
      model: 'custom-model-2',
      api_key: 'sk-file-key-5555',
    });
    assert.equal(saved.source, 'file');
    assert.equal(saved.configured, true);
    assert.equal(saved.api_key_masked, 'sk-***5555');
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('persisted file and PI_BASE_URL containing query or fragment never echo credentials in summary()', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-qecho-'));
  const secretPath = join(dir, 'llm-config.json');
  try {
    if (process.platform !== 'win32') await chmod(dir, 0o700);
    await writeFile(secretPath, JSON.stringify({
      version: 1,
      base_url: 'https://api.example.invalid/v1?api_key=sk-leaked-in-query',
      protocol: 'openai-completions',
      model: 'gpt-4o',
      api_key: 'sk-real-key-1234',
      updated_at: new Date().toISOString(),
    }), { mode: 0o600 });
    const fromBadFile = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    const fileSummary = JSON.stringify(fromBadFile.summary());
    assert(!fileSummary.includes('sk-leaked-in-query'));
    assert(!fileSummary.includes('?'));
    assert.equal(fromBadFile.summary().configured, false);

    const fromBadEnv = new LLMConfigStore({
      ENABLE_PI: '1',
      PI_BASE_URL: 'https://api.example.invalid/v1#token=sk-leaked-in-frag',
      PI_MODEL: 'gpt-4o',
      PI_API_KEY: 'sk-env-key-1234',
    });
    const envSummary = JSON.stringify(fromBadEnv.summary());
    assert(!envSummary.includes('sk-leaked-in-frag'));
    assert(!envSummary.includes('#'));
    assert.equal(fromBadEnv.summary().configured, false);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('Windows ACL tightens empty temp file by SID, verifies structured DACL JSON, and rolls back on failure', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-acl-'));
  const secretPath = join(dir, 'llm-config.json');
  const sid = 'S-1-5-21-100-200-300-1001';
  try {
    const calls: Array<{ cmd: string; args: string[]; targetEnv?: string | undefined; tmpSizeAtCall?: number | undefined }> = [];
    const okRunner: WindowsAclRunner = {
      platform: 'win32',
      exec(cmd, args, envOverrides) {
        const target = cmd === 'icacls' ? args[0] : envOverrides?.PP_ACL_TARGET;
        const tmpSizeAtCall = target && target.endsWith('.tmp') ? statSync(target).size : undefined;
        calls.push({ cmd, args, targetEnv: envOverrides?.PP_ACL_TARGET, tmpSizeAtCall });
        if (cmd === 'whoami') {
          return { status: 0, stdout: `"WORKSTATION\\Alice","${sid}"\r\n`, stderr: '' };
        }
        if (cmd === 'icacls') {
          return { status: 0, stdout: 'Successfully processed 1 files', stderr: '' };
        }
        if (cmd === 'powershell.exe') {
          return {
            status: 0,
            stdout: JSON.stringify({
              protected: true,
              rules: [{ sid, type: 'Allow', inherited: false, rights: 0x1f01ff }],
            }),
            stderr: '',
          };
        }
        return { status: 1, stdout: '', stderr: 'unexpected command' };
      },
    };

    const store = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath }, { windowsAclRunner: okRunner });
    await store.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'openai-completions',
      model: 'initial-model',
      api_key: 'sk-initial-key-1111',
    });

    assert.equal(calls.length, 3);
    assert.equal(calls[0]!.cmd, 'whoami');
    assert.equal(calls[1]!.cmd, 'icacls');
    assert.equal(calls[1]!.tmpSizeAtCall, 0);
    assert(calls[1]!.args.includes('/inheritance:r'));
    assert(calls[1]!.args.includes(`*${sid}:(F)`));
    assert.equal(calls[2]!.cmd, 'powershell.exe');
    assert.equal(calls[2]!.tmpSizeAtCall, 0);
    assert(calls[2]!.targetEnv?.endsWith('.tmp'));
    const initialContent = await readFile(secretPath, 'utf8');
    assert(initialContent.includes('initial-model'));

    // Failure in icacls rolls back cleanly
    const failingRunner: WindowsAclRunner = {
      platform: 'win32',
      exec(cmd) {
        if (cmd === 'whoami') return { status: 0, stdout: `"WORKSTATION\\Alice","${sid}"\r\n`, stderr: '' };
        return { status: 5, stdout: '', stderr: 'Access is denied.' };
      },
    };
    const storeFail = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath }, { windowsAclRunner: failingRunner });
    await assert.rejects(
      storeFail.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'new-model-should-not-persist',
        api_key: 'sk-new-key-2222',
      }),
      (err: any) => err.code === 'CONFIG_PERSIST_FAILED' && err.status === 500,
    );
    assert.equal(await readFile(secretPath, 'utf8'), initialContent);
    assert.equal(storeFail.summary().model, 'initial-model');
    assert.deepEqual(await readdir(dir), ['llm-config.json']);

    // Structured JSON verification catches leftover extra/inherited ACEs and rolls back
    const weakAclRunner: WindowsAclRunner = {
      platform: 'win32',
      exec(cmd) {
        if (cmd === 'whoami') return { status: 0, stdout: `"WORKSTATION\\Alice","${sid}"\r\n`, stderr: '' };
        if (cmd === 'icacls') return { status: 0, stdout: 'ok', stderr: '' };
        return {
          status: 0,
          stdout: JSON.stringify({
            protected: true,
            rules: [
              { sid, type: 'Allow', inherited: false, rights: 0x1f01ff },
              { sid: 'S-1-5-32-545', type: 'Allow', inherited: true, rights: 0x1200a9 },
            ],
          }),
          stderr: '',
        };
      },
    };
    const storeWeak = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath }, { windowsAclRunner: weakAclRunner });
    await assert.rejects(
      storeWeak.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'weak-acl-model',
        api_key: 'sk-weak-key-3333',
      }),
      (err: any) => err.code === 'CONFIG_PERSIST_FAILED' && err.status === 500,
    );
    assert.equal(await readFile(secretPath, 'utf8'), initialContent);
    assert.deepEqual(await readdir(dir), ['llm-config.json']);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('real Windows ACL persistence works on paths containing Chinese characters and spaces', { skip: process.platform !== 'win32' }, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-中文 目录-'));
  const secretPath = join(dir, '子目录 空间', '机密 配置.json');
  const fakeKey = 'sk-win-cjk-space-9876';
  try {
    const store = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    const saved = await store.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'openai-completions',
      model: 'gpt-4o-mini',
      api_key: fakeKey,
    });
    assert.equal(saved.configured, true);
    assert.equal(saved.api_key_masked, 'sk-***9876');

    const reloaded = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    assert.equal(reloaded.summary().configured, true);
    const resolved = reloaded.resolve();
    assert.equal(resolved.mode, 'custom');
    assert.equal(resolved.apiKey, fakeKey);
    assert.deepEqual(await readdir(dirname(secretPath)), ['机密 配置.json']);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});

test('createSafeLLMFetch pins validated IP in connection layer (single lookup, no DNS TOCTOU) and blocks redirects/rebinding', async () => {
  // Real local HTTP server verifying single connection-layer lookup & Host header preservation
  let receivedHost = '';
  let serverHits = 0;
  let redirectMode = false;
  const server = createServer((req, res) => {
    serverHits++;
    receivedHost = req.headers.host ?? '';
    if (redirectMode) {
      res.writeHead(307, { Location: 'https://evil.example/steal' });
      res.end('redirecting');
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/plain' });
    res.end('pinned-ok');
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const addr = server.address();
  assert(addr && typeof addr !== 'string');

  try {
    // Call #1 returns allowed loopback 127.0.0.1; call #2 would return metadata 169.254.169.254.
    // Connection-layer pinning performs ONLY 1 DNS resolution per connection so call #2 is never invoked!
    let lookupCalls = 0;
    const pinnedFetch = createSafeLLMFetch({}, {
      lookup: async () => {
        lookupCalls++;
        if (lookupCalls === 1) return [{ address: '127.0.0.1', family: 4 }];
        return [{ address: '169.254.169.254', family: 4 }];
      },
    });
    try {
      const resp = await pinnedFetch(`http://localhost:${addr.port}/v1/chat/completions`);
      assert.equal(resp.status, 200);
      assert.equal(await resp.text(), 'pinned-ok');
      assert.equal(lookupCalls, 1);
      assert.equal(receivedHost, `localhost:${addr.port}`);
      assert.equal(serverHits, 1);

      // Manual redirect block on real connection
      redirectMode = true;
      await assert.rejects(
        pinnedFetch(`http://127.0.0.1:${addr.port}/v1/chat/completions`),
        (err: any) => err.code === 'REDIRECT_BLOCKED',
      );
      redirectMode = false;
    } finally {
      await pinnedFetch.close();
    }

    // Non-localhost domain resolving to metadata / loopback / private IP is blocked at connection layer without hitting TCP
    for (const [host, ip] of [
      ['rebind-meta.example', '169.254.169.254'],
      ['rebind-loop.example', '127.0.0.1'],
      ['rebind-priv.example', '10.20.30.40'],
    ] as const) {
      let calls = 0;
      const blockedFetch = createSafeLLMFetch({}, {
        lookup: async () => {
          calls++;
          return [{ address: ip, family: 4 }];
        },
      });
      try {
        await assert.rejects(
          blockedFetch(`http://${host}:${addr.port}/v1/chat/completions`),
          (err: any) => err.code === 'BLOCKED_LLM_TARGET',
        );
        assert.equal(calls, 1);
      } finally {
        await blockedFetch.close();
      }
    }

    // Explicit opt-in allows private resolved IP
    let seenRedirect: RequestRedirect | undefined;
    const allowPrivateFetch = createSafeLLMFetch({ PI_ALLOW_PRIVATE_LLM_HOSTS: '1' }, {
      lookup: async () => [{ address: '10.20.30.40', family: 4 }],
      baseFetch: async (_input, init) => {
        seenRedirect = init?.redirect;
        return new Response('ok', { status: 200 });
      },
    });
    const okResp = await allowPrivateFetch('https://internal-llm.example.com/v1/chat/completions');
    assert.equal(okResp.status, 200);
    assert.equal(seenRedirect, 'manual');
  } finally {
    await new Promise<void>((resolveDone, reject) => server.close(err => (err ? reject(err) : resolveDone())));
  }
});

test('containsSecret catches raw, case-folded, URL-encoded (+/=?&), Base64, and Base64url variants', () => {
  const secret = 'sk-Mix+Test/Key=42?a&b';
  const urlEncoded = encodeURIComponent(secret);
  const b64 = Buffer.from(secret, 'utf8').toString('base64');
  const b64Unpadded = b64.replace(/=+$/, '');
  const b64Url = b64Unpadded.replace(/\+/g, '-').replace(/\//g, '_');

  // Prove the test sample genuinely transforms under both URL encoding and Base64
  assert.notEqual(urlEncoded, secret);
  assert.notEqual(b64, secret);
  assert.notEqual(b64Url, secret);

  assert.equal(containsSecret({ summary: 'safe', spec: { notes: ['ok'] } }, [secret]), false);
  assert.equal(containsSecret({ summary: 'safe', spec: { notes: [`key=${secret}`] } }, [secret]), true);
  assert.equal(containsSecret({ summary: secret.toLowerCase() }, [secret]), true);
  assert.equal(containsSecret({ summary: secret.toUpperCase() }, [secret]), true);
  assert.equal(containsSecret({ summary: urlEncoded }, [secret]), true);
  assert.equal(containsSecret({ summary: urlEncoded.toLowerCase() }, [secret]), true);
  assert.equal(containsSecret({ summary: b64 }, [secret]), true);
  assert.equal(containsSecret({ summary: b64Unpadded }, [secret]), true);
  assert.equal(containsSecret({ summary: b64Url }, [secret]), true);

  // Short valid 4-char key is also scanned (no length gap between validation and scanning)
  assert.equal(containsSecret({ summary: 'leaked sk-1 here' }, ['sk-1']), true);

  assert.throws(
    () => assertNoSecretInPayload({ summary: `leaked ${urlEncoded}` }, [secret]),
    (err: any) => err.code === 'SECRET_LEAK_BLOCKED' && err.status === 502 && !err.message.includes(secret) && !err.message.includes(urlEncoded),
  );
});

test('offline demo runtime is not blocked by synthetic placeholder Pi credentials like "demo"', async () => {
  const service = new PlannerService({
    ENABLE_PI: '1',
    PI_BASE_URL: 'https://relay.example.invalid/v1',
    PI_MODEL: 'gpt-4o-mini',
    PI_API_KEY: 'demo',
  });
  const result = await service.plan({
    run_id: 'run-demo-with-placeholder-key',
    request: '比较 MZI 四个宽度的容差',
    workflow: 'improve',
    runtime: 'demo',
    execution_mode: 'demo',
    budget: { max_trials: 12, timeout_seconds: 60 },
  });
  assert.equal(result.runtime, 'demo');
  assert.equal(result.spec.execution_mode, 'demo');
});

test('classifyProbeError maps upstream failures to fixed local messages without relaying raw upstream text', () => {
  const rawLeak = 'RAW_UPSTREAM_MARKER_XYZ sk-secret-123456';
  const msg401 = classifyProbeError(`401 Unauthorized: ${rawLeak}`);
  assert.match(msg401, /HTTP 401/);
  assert(!msg401.includes('RAW_UPSTREAM_MARKER_XYZ'));
  assert(!msg401.includes('sk-secret-123456'));

  const msg429 = classifyProbeError(Object.assign(new Error(rawLeak), { status: 429 }));
  assert.match(msg429, /HTTP 429/);
  assert(!msg429.includes('RAW_UPSTREAM_MARKER_XYZ'));

  const sanitized = sanitizeLLMError(
    new Error('401 Unauthorized: Authorization: Bearer sk-super-secret-value-9999 failed'),
    ['sk-super-secret-value-9999'],
  );
  assert(!sanitized.includes('sk-super-secret-value-9999'));
  assert(sanitized.includes('[REDACTED]'));
});

test('token-free Harness server strictly validates loopback Host and remoteAddress (rejects NAT64 and IPv4-compatible IPv6)', async () => {
  assert.equal(isStrictLoopbackIP('127.0.0.1'), true);
  assert.equal(isStrictLoopbackIP('::1'), true);
  assert.equal(isStrictLoopbackIP('::ffff:127.0.0.1'), true);
  // Explicitly reject NAT64 and IPv4-compatible IPv6
  assert.equal(isStrictLoopbackIP('64:ff9b::127.0.0.1'), false);
  assert.equal(isStrictLoopbackIP('::127.0.0.1'), false);

  assert.equal(isLoopbackHostHeader('localhost:8090'), true);
  assert.equal(isLoopbackHostHeader('127.0.0.1:8090'), true);
  assert.equal(isLoopbackHostHeader('[::1]:8090'), true);
  assert.equal(isLoopbackHostHeader('[::ffff:127.0.0.1]:8090'), true);
  assert.equal(isLoopbackHostHeader('[64:ff9b::127.0.0.1]:8090'), false);
  assert.equal(isLoopbackHostHeader('[::127.0.0.1]:8090'), false);
  assert.equal(isLoopbackHostHeader('evil.example:8090'), false);
  assert.equal(isLoopbackHostHeader(undefined), false);

  assert.equal(isLoopbackRemoteAddress('127.0.0.1'), true);
  assert.equal(isLoopbackRemoteAddress('::1'), true);
  assert.equal(isLoopbackRemoteAddress('::ffff:127.0.0.1'), true);
  assert.equal(isLoopbackRemoteAddress('64:ff9b::127.0.0.1'), false);
  assert.equal(isLoopbackRemoteAddress('::127.0.0.1'), false);
  assert.equal(isLoopbackRemoteAddress('192.168.1.50'), false);

  const server = createHarnessServer(new PlannerService({}), '');
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const addr = server.address();
  assert(addr && typeof addr !== 'string');
  try {
    const okRes = await fetch(`http://127.0.0.1:${addr.port}/v1/llm-config`);
    assert.equal(okRes.status, 200);

    const { request: httpRequest } = await import('node:http');
    for (const badHostHeader of ['rebound.attacker.example:8090', '[64:ff9b::127.0.0.1]:8090', '[::127.0.0.1]:8090']) {
      const badHost = await new Promise<{ status: number; body: string }>((resolveReq, rejectReq) => {
        const req = httpRequest({
          host: '127.0.0.1',
          port: addr.port,
          path: '/v1/llm-config',
          method: 'GET',
          headers: { Host: badHostHeader },
        }, res => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.once('end', () => resolveReq({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') }));
        });
        req.once('error', rejectReq);
        req.end();
      });
      assert.equal(badHost.status, 403);
      assert.match(badHost.body, /HOST_DENIED/);
    }

    for (const badRemote of ['192.168.1.99', '64:ff9b::127.0.0.1', '::127.0.0.1']) {
      const synthetic = await new Promise<{ status: number; body: string }>((resolveReq) => {
        let status = 0;
        const chunks: string[] = [];
        const fakeReq: any = {
          method: 'GET',
          url: '/v1/llm-config',
          headers: { host: '127.0.0.1:8090' },
          socket: { remoteAddress: badRemote },
        };
        const fakeRes: any = {
          headersSent: false,
          destroyed: false,
          writeHead(code: number) { status = code; this.headersSent = true; },
          end(chunk?: string) { if (chunk) chunks.push(chunk); resolveReq({ status, body: chunks.join('') }); },
        };
        server.emit('request', fakeReq, fakeRes);
      });
      assert.equal(synthetic.status, 403);
      assert.match(synthetic.body, /FORBIDDEN_REMOTE/);
    }
  } finally {
    await new Promise<void>((resolveDone, reject) => server.close(err => (err ? reject(err) : resolveDone())));
  }
});

test('HTTP /v1/llm-config, /v1/llm-config/test (no raw error relay), redirect block, leak rejection, and Spec v2.0 plan()', { skip: !packageInstalled('@earendil-works/pi-coding-agent') }, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-http-'));
  const secretPath = join(dir, 'llm-config.json');
  const testSecret = 'sk-Mock+Secret/Key=7788?a&b';
  const harnessToken = 'harness-token-secret-1234567890';
  const demoV2Plan = await new DemoAdapter().plan({
    run_id: 'run-demo-seed',
    request: 'Design MMI',
    workflow: 'design',
    runtime: 'demo',
    execution_mode: 'demo',
    spec_version: '2.0',
    budget: { max_trials: 12, timeout_seconds: 120 },
  }, new AbortController().signal);

  let trapHits = 0;
  const trapServer = createServer((_req, res) => {
    trapHits++;
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end('{}');
  });
  trapServer.listen(0, '127.0.0.1');
  await once(trapServer, 'listening');
  const trapAddr = trapServer.address();
  assert(trapAddr && typeof trapAddr !== 'string');
  const trapUrl = `http://127.0.0.1:${trapAddr.port}/v1/chat/completions`;

  let mode: 'probe-ok' | 'probe-fail' | 'probe-redirect' | 'plan-v2' | 'plan-v2-leak' = 'probe-ok';
  let planTurn = 0;

  try {
    await withMockOpenAIServer((body, authHeader) => {
      if (mode === 'probe-redirect') {
        return {
          status: 307,
          contentType: 'text/plain',
          headers: { Location: trapUrl },
          body: 'redirecting',
        };
      }
      if (mode === 'probe-ok') {
        assert.equal(authHeader, `Bearer ${testSecret}`);
        assert.equal(body.model, 'mock-gpt-v2');
        return {
          body: sseFrames([
            { id: 'c1', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2', choices: [{ index: 0, delta: { role: 'assistant', content: 'OK' }, finish_reason: null }] },
            { id: 'c1', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
          ]),
        };
      }
      if (mode === 'probe-fail') {
        return {
          status: 401,
          contentType: 'application/json',
          body: JSON.stringify({
            error: { message: `RAW_UPSTREAM_SECRET_MARKER Invalid API key provided: ${testSecret}` },
          }),
        };
      }
      planTurn++;
      if (planTurn === 1) {
        return {
          body: sseFrames([
            {
              id: 'p1', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2',
              choices: [{ index: 0, delta: { role: 'assistant', tool_calls: [{ index: 0, id: 'call_contract', type: 'function', function: { name: 'read_simulation_contract', arguments: '{}' } }] }, finish_reason: null }],
            },
            { id: 'p1', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
          ]),
        };
      }
      if (planTurn === 2) {
        const summary = mode === 'plan-v2-leak'
          ? `Echoed encoded secret ${encodeURIComponent(testSecret)} in upstream proposal`
          : 'Custom LLM Spec v2.0 MMI proposal';
        return {
          body: sseFrames([
            {
              id: 'p2', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2',
              choices: [{
                index: 0,
                delta: {
                  role: 'assistant',
                  tool_calls: [{
                    index: 0,
                    id: 'call_propose',
                    type: 'function',
                    function: { name: 'propose_experiment', arguments: JSON.stringify({ summary, spec: demoV2Plan.spec }) },
                  }],
                },
                finish_reason: null,
              }],
            },
            { id: 'p2', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
          ]),
        };
      }
      return {
        body: sseFrames([
          { id: 'p3', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2', choices: [{ index: 0, delta: { role: 'assistant', content: 'Proposal submitted.' }, finish_reason: null }] },
          { id: 'p3', object: 'chat.completion.chunk', created: 1, model: 'mock-gpt-v2', choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] },
        ]),
      };
    }, async (mockBaseUrl) => {
      const env = { PI_LLM_CONFIG_PATH: secretPath, HARNESS_TOKEN: harnessToken };
      const store = new LLMConfigStore(env);
      const service = new PlannerService(env, { adapters: [new DemoAdapter(), new PiAdapter(env, store)] });
      const server = createHarnessServer(service, harnessToken);
      server.listen(0, '127.0.0.1');
      await once(server, 'listening');
      const addr = server.address();
      assert(addr && typeof addr !== 'string');
      const base = `http://127.0.0.1:${addr.port}`;
      const headers = { Authorization: `Bearer ${harnessToken}`, 'Content-Type': 'application/json' };
      try {
        assert.equal((await fetch(`${base}/v1/llm-config`)).status, 401);
        assert.equal((await fetch(`${base}/v1/status`)).status, 401);

        const putRes = await fetch(`${base}/v1/llm-config`, {
          method: 'PUT',
          headers,
          body: JSON.stringify({
            base_url: mockBaseUrl,
            protocol: 'openai-completions',
            model: 'mock-gpt-v2',
            api_key: testSecret,
          }),
        });
        assert.equal(putRes.status, 200);
        const putText = await putRes.text();
        assert(!putText.includes(testSecret));
        const putJson = JSON.parse(putText);
        assert.equal(putJson.configured, true);
        assert.equal(putJson.api_key_masked, 'sk-***?a&b');

        const crossEndpointRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ base_url: `http://127.0.0.1:${trapAddr.port}/v1`, protocol: 'openai-completions', model: 'mock-gpt-v2' }),
        });
        assert.equal(crossEndpointRes.status, 400);
        assert.equal(trapHits, 0);

        mode = 'probe-ok';
        const testOkRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ base_url: mockBaseUrl, protocol: 'openai-completions', model: 'mock-gpt-v2' }),
        });
        assert.equal(testOkRes.status, 200);
        const testOkJson: any = await testOkRes.json();
        assert.equal(testOkJson.ok, true);
        assert.equal(testOkJson.model, 'mock-gpt-v2');

        // 307 redirect blocked with fixed local code, trapServer NOT hit
        mode = 'probe-redirect';
        const testRedirRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({}),
        });
        assert.equal(testRedirRes.status, 200);
        const testRedirJson: any = await testRedirRes.json();
        assert.equal(testRedirJson.ok, false);
        assert.match(testRedirJson.message, /REDIRECT_BLOCKED/);
        assert(!testRedirJson.message.includes(testSecret));
        assert.equal(trapHits, 0);

        // Upstream 401 error returns fixed local HTTP 401 classification, NEVER relaying raw upstream text
        mode = 'probe-fail';
        const testFailRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({}),
        });
        assert.equal(testFailRes.status, 200);
        const testFailText = await testFailRes.text();
        assert(!testFailText.includes(testSecret));
        assert(!testFailText.includes('RAW_UPSTREAM_SECRET_MARKER'));
        const testFailJson = JSON.parse(testFailText);
        assert.equal(testFailJson.ok, false);
        assert.match(testFailJson.message, /HTTP 401/);

        // Encoded active key echoed in upstream proposal is blocked with 502 SECRET_LEAK_BLOCKED
        mode = 'plan-v2-leak';
        planTurn = 0;
        const leakPlanRes = await fetch(`${base}/v1/plan`, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            run_id: 'run-custom-llm-v2-leak',
            request: '使用 MODE EME 规划 SOI 220nm MMI 分束器',
            workflow: 'design',
            runtime: 'pi',
            execution_mode: 'demo',
            spec_version: '2.0',
            budget: { max_trials: 12, timeout_seconds: 60 },
          } satisfies PlanRequest),
        });
        assert.equal(leakPlanRes.status, 502);
        const leakPlanText = await leakPlanRes.text();
        assert(!leakPlanText.includes(testSecret));
        assert(!leakPlanText.includes(encodeURIComponent(testSecret)));
        assert.match(leakPlanText, /SECRET_LEAK_BLOCKED/);

        // Clean Spec v2.0 planning via custom registered provider works end-to-end
        mode = 'plan-v2';
        planTurn = 0;
        const planPayload: PlanRequest = {
          run_id: 'run-custom-llm-v2',
          request: '使用 MODE EME 规划 SOI 220nm MMI 分束器',
          workflow: 'design',
          runtime: 'pi',
          execution_mode: 'demo',
          spec_version: '2.0',
          budget: { max_trials: 12, timeout_seconds: 60 },
        };
        const planRes = await fetch(`${base}/v1/plan`, {
          method: 'POST',
          headers,
          body: JSON.stringify(planPayload),
        });
        assert.equal(planRes.status, 200);
        const planJson: any = await planRes.json();
        assert.equal(planJson.runtime, 'pi');
        assert.equal(planJson.spec.version, '2.0');
        assert.equal(planJson.spec.engine, 'mode_eme');
        assert(planTurn >= 2);
      } finally {
        await new Promise<void>((resolveDone, reject) => server.close(err => (err ? reject(err) : resolveDone())));
        await rm(dir, { recursive: true, force: true });
      }
    });
  } finally {
    await new Promise<void>((resolveDone, reject) => trapServer.close(err => (err ? reject(err) : resolveDone())));
  }
});

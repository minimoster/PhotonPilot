import assert from 'node:assert/strict';
import { test } from 'node:test';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { mkdtemp, readdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createHarnessServer, isLoopbackHostHeader, isLoopbackRemoteAddress } from '../src/server.js';
import { PlannerService } from '../src/service.js';
import { DemoAdapter } from '../src/adapters/demo.js';
import { PiAdapter } from '../src/adapters/pi.js';
import { packageInstalled } from '../src/adapters/common.js';
import {
  assertNoSecretInPayload,
  containsSecret,
  createSafeLLMFetch,
  defaultLLMConfigPath,
  LLMConfigStore,
  maskApiKey,
  normalizeLLMEndpoint,
  parseLLMConfigUpdate,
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

test('defaultLLMConfigPath places secret file outside repository root on Windows and POSIX', () => {
  const winPath = defaultLLMConfigPath({ LOCALAPPDATA: 'C:\\Users\\Demo\\AppData\\Local' }, 'win32');
  assert(winPath.endsWith(join('PhotonPilot', 'llm-config.json')));
  assert(!winPath.includes('.data'));

  const xdgPath = defaultLLMConfigPath({ XDG_CONFIG_HOME: '/tmp/xdg-home' }, 'linux');
  assert.equal(xdgPath, resolve('/tmp/xdg-home', 'photonpilot', 'llm-config.json'));

  const posixDefault = defaultLLMConfigPath({}, 'darwin');
  assert(posixDefault.endsWith(join('.config', 'photonpilot', 'llm-config.json')));
});

test('URL, protocol, model and key validation enforces query/fragment ban, control chars, Unicode/byte limits and SSRF policy', () => {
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

  // Unified Unicode code-point, UTF-8 byte, and C0/C1 control char validation
  assert.equal(validateModel('模型-v2'), '模型-v2');
  assert.throws(() => validateModel('a'.repeat(257)), /model/);
  assert.throws(() => validateModel('光'.repeat(342)), /model/); // 342 * 3 = 1026 bytes > 1024
  assert.throws(() => validateModel('bad\u009fmodel'), /model/);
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
    () => parseLLMConfigUpdate({ base_url: 'https://api.example.com/v1', model: 'm', api_key: 'k', clear_api_key: true }),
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
    }

    // Restart: new store instance loads persisted config automatically.
    const store2 = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    assert.equal(store2.summary().configured, true);
    assert.equal(store2.summary().model, 'gpt-4o-mini');
    const resolved2 = store2.resolve();
    assert.equal(resolved2.mode, 'custom');
    assert.equal(resolved2.apiKey, fakeKey);

    // Same normalized endpoint (case + default port + trailing slash) changing only model preserves key.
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

    // Changing base_url with blank api_key MUST reject (never forward old key to new host).
    await assert.rejects(
      store2.update({
        base_url: 'https://attacker.example.invalid/v1',
        protocol: 'openai-completions',
        model: 'gpt-4.1-mini',
        api_key: '',
      }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );

    // Changing protocol with blank api_key MUST also reject.
    await assert.rejects(
      store2.update({
        base_url: 'https://relay.example.invalid/v1',
        protocol: 'anthropic-messages',
        model: 'claude-sonnet-4-5',
        api_key: '',
      }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );

    // resolveTestTarget also blocks blank api_key when base_url or protocol differs.
    assert.throws(
      () => store2.resolveTestTarget({ base_url: 'https://attacker.example.invalid/v1', protocol: 'openai-completions', model: 'gpt-4.1-mini' }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );
    assert.throws(
      () => store2.resolveTestTarget({ base_url: 'https://relay.example.invalid/v1', protocol: 'anthropic-messages', model: 'claude-sonnet-4-5' }),
      (err: any) => err.code === 'API_KEY_REQUIRED_FOR_ENDPOINT' && err.status === 400,
    );
    // Same normalized endpoint test reuses saved key.
    const sameTestTarget = store2.resolveTestTarget({ base_url: 'https://relay.example.invalid/v1', protocol: 'openai-completions', model: 'gpt-4.1-mini' });
    assert.equal(sameTestTarget.apiKey, fakeKey);

    // Explicit clear_api_key clears key and marks unconfigured (even across protocol change).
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

    // Same-endpoint blank save MUST NOT silently create a keyless file that disables env.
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

    // Different endpoint blank save against env MUST reject as endpoint change.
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

    // Same-endpoint test can reuse env key without writing a file.
    assert.equal(
      store.resolveTestTarget({ base_url: 'https://custom.example.invalid/v1/', protocol: 'openai-responses', model: 'custom-model-2' }).apiKey,
      'sk-env-custom-key-4321',
    );

    // Explicit api_key persists to file cleanly.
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
    // Legacy/tampered file with ?api_key=... in base_url
    await writeFile(secretPath, JSON.stringify({
      version: 1,
      base_url: 'https://api.example.invalid/v1?api_key=sk-leaked-in-query',
      protocol: 'openai-completions',
      model: 'gpt-4o',
      api_key: 'sk-real-key-1234',
      updated_at: new Date().toISOString(),
    }));
    const fromBadFile = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath });
    const fileSummary = JSON.stringify(fromBadFile.summary());
    assert(!fileSummary.includes('sk-leaked-in-query'));
    assert(!fileSummary.includes('?'));
    assert.equal(fromBadFile.summary().configured, false);

    // Env with query/fragment in PI_BASE_URL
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

test('Windows ACL tightens empty temp file by SID before plaintext write and rolls back on ACL failure', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-acl-'));
  const secretPath = join(dir, 'llm-config.json');
  try {
    const calls: Array<{ cmd: string; args: string[]; tmpSizeAtCall?: number }> = [];
    const okRunner: WindowsAclRunner = {
      platform: 'win32',
      exec(cmd, args) {
        let tmpSizeAtCall: number | undefined;
        if (cmd === 'icacls' && args[0] && args[0].endsWith('.tmp')) {
          tmpSizeAtCall = statSync(args[0]).size;
        }
        calls.push({ cmd, args, tmpSizeAtCall });
        if (cmd === 'whoami') {
          return { status: 0, stdout: '"WORKSTATION\\Alice","S-1-5-21-100-200-300-1001"\r\n', stderr: '' };
        }
        if (cmd === 'icacls' && args.length > 1) {
          return { status: 0, stdout: 'Successfully processed 1 files', stderr: '' };
        }
        return {
          status: 0,
          stdout: `${args[0]} WORKSTATION\\Alice:(F)\n\nSuccessfully processed 1 files\n`,
          stderr: '',
        };
      },
    };

    const store = new LLMConfigStore({ PI_LLM_CONFIG_PATH: secretPath }, { windowsAclRunner: okRunner });
    await store.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'openai-completions',
      model: 'initial-model',
      api_key: 'sk-initial-key-1111',
    });

    // Verify ACL was applied via SID on a 0-byte empty temp file BEFORE plaintext was written.
    assert.equal(calls.length, 3);
    assert.equal(calls[0]!.cmd, 'whoami');
    assert.equal(calls[1]!.cmd, 'icacls');
    assert.equal(calls[1]!.tmpSizeAtCall, 0);
    assert(calls[1]!.args.includes('/inheritance:r'));
    assert(calls[1]!.args.includes('*S-1-5-21-100-200-300-1001:(F)'));
    assert.equal(calls[2]!.tmpSizeAtCall, 0);
    const initialContent = await readFile(secretPath, 'utf8');
    assert(initialContent.includes('initial-model'));

    // Now simulate icacls failure: must abort, remove temp file, and preserve previous file untouched.
    const failingRunner: WindowsAclRunner = {
      platform: 'win32',
      exec(cmd, args) {
        if (cmd === 'whoami') {
          return { status: 0, stdout: '"WORKSTATION\\Alice","S-1-5-21-100-200-300-1001"\r\n', stderr: '' };
        }
        if (cmd === 'icacls' && args.length > 1) {
          return { status: 5, stdout: '', stderr: 'Access is denied.' };
        }
        return { status: 0, stdout: '', stderr: '' };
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
    assert.deepEqual(await readdir(dir), ['llm-config.json']); // no leftover .tmp files

    // Also verify ACL verification catches leftover broad/inherited ACEs and rolls back.
    const weakAclRunner: WindowsAclRunner = {
      platform: 'win32',
      exec(cmd, args) {
        if (cmd === 'whoami') {
          return { status: 0, stdout: '"WORKSTATION\\Alice","S-1-5-21-100-200-300-1001"\r\n', stderr: '' };
        }
        if (cmd === 'icacls' && args.length > 1) {
          return { status: 0, stdout: 'ok', stderr: '' };
        }
        return {
          status: 0,
          stdout: `${args[0]} WORKSTATION\\Alice:(F)\n BUILTIN\\Users:(I)(RX)\n\nSuccessfully processed 1 files\n`,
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

test('createSafeLLMFetch blocks redirects, DNS rebinding, cloud metadata, and private hosts by default', async () => {
  // DNS rebinding to metadata / loopback / private IP is blocked
  const rebindToMeta = createSafeLLMFetch({}, {
    lookup: async () => [{ address: '169.254.169.254', family: 4 }],
    baseFetch: async () => { throw new Error('must not execute fetch'); },
  });
  await assert.rejects(
    rebindToMeta('https://rebind.example.com/v1/chat/completions'),
    (err: any) => err.code === 'BLOCKED_LLM_TARGET',
  );

  const rebindToLoopback = createSafeLLMFetch({}, {
    lookup: async () => [{ address: '127.0.0.1', family: 4 }],
    baseFetch: async () => { throw new Error('must not execute fetch'); },
  });
  await assert.rejects(
    rebindToLoopback('https://rebind-local.example.com/v1/chat/completions'),
    (err: any) => err.code === 'BLOCKED_LLM_TARGET',
  );

  const rebindToPrivate = createSafeLLMFetch({}, {
    lookup: async () => [{ address: '10.20.30.40', family: 4 }],
    baseFetch: async () => { throw new Error('must not execute fetch'); },
  });
  await assert.rejects(
    rebindToPrivate('https://internal-llm.example.com/v1/chat/completions'),
    (err: any) => err.code === 'BLOCKED_LLM_TARGET',
  );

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

  // HTTP 307 redirect is explicitly rejected without following
  const redirectFetch = createSafeLLMFetch({}, {
    lookup: async () => [{ address: '93.184.216.34', family: 4 }],
    baseFetch: async () => new Response(null, { status: 307, headers: { Location: 'https://evil.example/steal' } }),
  });
  await assert.rejects(
    redirectFetch('https://api.example.com/v1/chat/completions', { headers: { Authorization: 'Bearer sk-secret' } }),
    (err: any) => err.code === 'REDIRECT_BLOCKED',
  );
});

test('containsSecret and assertNoSecretInPayload reject nested/encoded key echoes without leaking secrets', () => {
  const secret = 'sk-proposal-secret-991122';
  assert.equal(containsSecret({ summary: 'safe', spec: { notes: ['ok'] } }, [secret]), false);
  assert.equal(containsSecret({ summary: 'safe', spec: { notes: [`key=${secret}`] } }, [secret]), true);
  assert.equal(containsSecret({ summary: encodeURIComponent(secret) }, [secret]), true);
  assert.throws(
    () => assertNoSecretInPayload({ summary: `leaked ${secret}` }, [secret]),
    (err: any) => err.code === 'SECRET_LEAK_BLOCKED' && err.status === 502 && !err.message.includes(secret),
  );
});

test('sanitizeLLMError strips secrets, Authorization headers, and key patterns', () => {
  const secret = 'sk-super-secret-value-9999';
  const sanitized = sanitizeLLMError(
    new Error(`401 Unauthorized: Authorization: Bearer ${secret} failed for key=${secret} and sk-anothersecret123`),
    [secret],
  );
  assert(!sanitized.includes(secret));
  assert(!sanitized.includes('sk-anothersecret123'));
  assert(sanitized.includes('[REDACTED]'));
});

test('token-free Harness server enforces loopback Host header and loopback remote address for no-Origin GET', async () => {
  assert.equal(isLoopbackHostHeader('localhost:8090'), true);
  assert.equal(isLoopbackHostHeader('127.0.0.1:8090'), true);
  assert.equal(isLoopbackHostHeader('[::1]:8090'), true);
  assert.equal(isLoopbackHostHeader('evil.example:8090'), false);
  assert.equal(isLoopbackHostHeader(undefined), false);
  assert.equal(isLoopbackRemoteAddress('127.0.0.1'), true);
  assert.equal(isLoopbackRemoteAddress('::1'), true);
  assert.equal(isLoopbackRemoteAddress('::ffff:127.0.0.1'), true);
  assert.equal(isLoopbackRemoteAddress('192.168.1.50'), false);
  assert.equal(isLoopbackRemoteAddress('10.0.0.8'), false);

  const server = createHarnessServer(new PlannerService({}), '');
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const addr = server.address();
  assert(addr && typeof addr !== 'string');
  try {
    // Valid loopback Host succeeds in token-free mode
    const okRes = await fetch(`http://127.0.0.1:${addr.port}/v1/llm-config`);
    assert.equal(okRes.status, 200);

    // DNS-rebound Host header is rejected with 403 HOST_DENIED via raw HTTP request
    const { request: httpRequest } = await import('node:http');
    const badHost = await new Promise<{ status: number; body: string }>((resolveReq, rejectReq) => {
      const req = httpRequest({
        host: '127.0.0.1',
        port: addr.port,
        path: '/v1/llm-config',
        method: 'GET',
        headers: { Host: 'rebound.attacker.example:8090' },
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

    // Synthetic non-loopback socket with no Origin header is rejected with 403 FORBIDDEN_REMOTE
    const synthetic = await new Promise<{ status: number; body: string }>((resolveReq) => {
      let status = 0;
      const chunks: string[] = [];
      const fakeReq: any = {
        method: 'GET',
        url: '/v1/llm-config',
        headers: { host: '127.0.0.1:8090' },
        socket: { remoteAddress: '192.168.1.99' },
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
  } finally {
    await new Promise<void>((resolveDone, reject) => server.close(err => (err ? reject(err) : resolveDone())));
  }
});

test('HTTP /v1/llm-config, /v1/llm-config/test, redirect block, leak rejection, and Spec v2.0 plan() via local mock OpenAI server', { skip: !packageInstalled('@earendil-works/pi-coding-agent') }, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-http-'));
  const secretPath = join(dir, 'llm-config.json');
  const testSecret = 'sk-mock-secret-key-778899';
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

  // Trap server that must NEVER receive a redirected request containing testSecret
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
            error: { message: `Invalid API key provided: ${testSecret}; Authorization: Bearer ${testSecret}` },
          }),
        };
      }
      // plan-v2 or plan-v2-leak multi-turn tool calls through real Pi AgentSession + OpenAI SSE protocol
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
          ? `Echoed secret ${testSecret} in upstream proposal`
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
        // Auth enforced
        assert.equal((await fetch(`${base}/v1/llm-config`)).status, 401);
        assert.equal((await fetch(`${base}/v1/status`)).status, 401);

        // Save custom config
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
        assert.equal(putJson.api_key_masked, 'sk-***8899');

        // Test connection against a DIFFERENT endpoint with blank api_key -> 400 (never forwards key)
        const crossEndpointRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ base_url: `http://127.0.0.1:${trapAddr.port}/v1`, protocol: 'openai-completions', model: 'mock-gpt-v2' }),
        });
        assert.equal(crossEndpointRes.status, 400);
        assert.equal(trapHits, 0);

        // Test connection using saved key (blank api_key in body) -> success
        mode = 'probe-ok';
        const testOkRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({ base_url: mockBaseUrl, protocol: 'openai-completions', model: 'mock-gpt-v2' }),
        });
        assert.equal(testOkRes.status, 200);
        const testOkText = await testOkRes.text();
        assert(!testOkText.includes(testSecret));
        const testOkJson = JSON.parse(testOkText);
        assert.equal(testOkJson.ok, true);
        assert.equal(testOkJson.model, 'mock-gpt-v2');

        // Test connection when upstream returns 307 redirect -> blocked, trapServer NOT hit, zero key leakage
        mode = 'probe-redirect';
        const testRedirRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({}),
        });
        assert.equal(testRedirRes.status, 200);
        const testRedirJson: any = await testRedirRes.json();
        assert.equal(testRedirJson.ok, false);
        assert.match(testRedirJson.message, /redirect/i);
        assert(!testRedirJson.message.includes(testSecret));
        assert.equal(trapHits, 0);

        // Test connection upstream error -> sanitized, zero key leakage
        mode = 'probe-fail';
        const testFailRes = await fetch(`${base}/v1/llm-config/test`, {
          method: 'POST',
          headers,
          body: JSON.stringify({}),
        });
        assert.equal(testFailRes.status, 200);
        const testFailText = await testFailRes.text();
        assert(!testFailText.includes(testSecret));
        const testFailJson = JSON.parse(testFailText);
        assert.equal(testFailJson.ok, false);
        assert(testFailJson.message.includes('[REDACTED]') || testFailJson.message.length > 0);

        // Upstream proposal echoing active API key MUST be rejected with 502 SECRET_LEAK_BLOCKED and zero key in response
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
        assert.match(leakPlanText, /SECRET_LEAK_BLOCKED/);

        // Real Spec v2.0 planning via custom registered provider against local mock OpenAI server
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
        assert.equal(planJson.spec.template, 'universal-lumerical-v2');
        assert.equal(planJson.spec.engine, 'mode_eme');
        assert.equal(planJson.spec.device_pack, 'mmi_splitter');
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

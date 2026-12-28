import assert from 'node:assert/strict';
import { test } from 'node:test';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHarnessServer } from '../src/server.js';
import { PlannerService } from '../src/service.js';
import { DemoAdapter } from '../src/adapters/demo.js';
import { packageInstalled } from '../src/adapters/common.js';
import {
  LLMConfigStore,
  maskApiKey,
  parseLLMConfigUpdate,
  sanitizeLLMError,
  validateBaseUrl,
} from '../src/llm-config.js';
import type { PlanRequest } from '../src/types.js';

function sseFrames(chunks: unknown[]): string {
  return chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n';
}

async function withMockOpenAIServer(
  handler: (reqBody: any, authHeader: string | undefined, turn: number) => { status?: number; body: string; contentType?: string },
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
      res.writeHead(reply.status ?? 200, { 'Content-Type': reply.contentType ?? 'text/event-stream' });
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
    await new Promise<void>((resolve, reject) => server.close(err => (err ? reject(err) : resolve())));
  }
}

test('URL, protocol, model and key validation rejects malformed inputs and embedded credentials', () => {
  assert.equal(validateBaseUrl('https://api.openai.com/v1'), 'https://api.openai.com/v1');
  assert.equal(validateBaseUrl('http://127.0.0.1:11434/v1'), 'http://127.0.0.1:11434/v1');
  for (const bad of [
    '',
    'ftp://example.com/v1',
    'file:///etc/passwd',
    'https://user:pass@api.example.com/v1',
    'https://user@api.example.com/v1',
    'https://@api.example.com/v1',
    'https://api.example.com/v1\r\nX-Injected: 1',
    'https://api.example.com/v 1',
    'not-a-url',
  ]) {
    assert.throws(() => validateBaseUrl(bad), /base_url/);
  }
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

test('LLMConfigStore persists secret atomically, reloads on restart, preserves blank key, and supports clear_api_key', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-cfg-'));
  const secretPath = join(dir, 'nested', 'llm-secret.json');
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
    assert.equal(store2.summary().source, 'file');
    assert.equal(store2.summary().model, 'gpt-4o-mini');
    assert.equal(store2.summary().api_key_masked, 'sk-***9876');
    const resolved2 = store2.resolve();
    assert.equal(resolved2.mode, 'custom');
    assert.equal(resolved2.apiKey, fakeKey);

    // Updating model with blank api_key preserves existing key.
    const updated = await store2.update({
      base_url: 'https://relay.example.invalid/v1',
      protocol: 'anthropic-messages',
      model: 'claude-sonnet-4-5',
      api_key: '',
    });
    assert.equal(updated.configured, true);
    assert.equal(updated.protocol, 'anthropic-messages');
    assert.equal(updated.model, 'claude-sonnet-4-5');
    assert.equal(updated.api_key_masked, 'sk-***9876');
    const resolvedUpdated = store2.resolve();
    assert.equal(resolvedUpdated.mode, 'custom');
    assert.equal(resolvedUpdated.apiKey, fakeKey);

    // Explicit clear_api_key clears key and marks unconfigured.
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

test('env custom LLM configuration (PI_BASE_URL + PI_API_PROTOCOL) works and is compatible with builtin PI_PROVIDER', () => {
  const customEnvStore = new LLMConfigStore({
    ENABLE_PI: '1',
    PI_BASE_URL: 'https://custom.example.invalid/v1',
    PI_API_PROTOCOL: 'openai-responses',
    PI_MODEL: 'custom-model-1',
    PI_API_KEY: 'sk-env-custom-key-4321',
  });
  const res = customEnvStore.resolve();
  assert.equal(res.mode, 'custom');
  assert.equal(res.source, 'env');
  assert.equal(res.protocol, 'openai-responses');
  assert.equal(res.baseUrl, 'https://custom.example.invalid/v1');
  assert.equal(customEnvStore.summary().api_key_masked, 'sk-***4321');

  const builtinEnvStore = new LLMConfigStore({
    ENABLE_PI: '1',
    PI_PROVIDER: 'anthropic',
    PI_MODEL: 'claude-sonnet',
    PI_API_KEY: 'sk-ant-builtin-5678',
  });
  const builtin = builtinEnvStore.resolve();
  assert.equal(builtin.mode, 'builtin');
  assert.equal(builtin.provider, 'anthropic');
  assert.equal(builtinEnvStore.summary().configured, true);
  assert.equal(builtinEnvStore.summary().source, 'env');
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

test('HTTP /v1/llm-config, /v1/llm-config/test, /v1/status, and real Spec v2.0 plan() via local mock OpenAI server', { skip: !packageInstalled('@earendil-works/pi-coding-agent') }, async () => {
  const dir = await mkdtemp(join(tmpdir(), 'photonpilot-llm-http-'));
  const secretPath = join(dir, 'llm-secret.json');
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

  let mode: 'probe-ok' | 'probe-fail' | 'plan-v2' = 'probe-ok';
  let planTurn = 0;

  await withMockOpenAIServer((body, authHeader) => {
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
    // plan-v2 multi-turn tool calls through real Pi AgentSession + OpenAI SSE protocol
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
                  function: { name: 'propose_experiment', arguments: JSON.stringify({ summary: 'Custom LLM Spec v2.0 MMI proposal', spec: demoV2Plan.spec }) },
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
    const service = new PlannerService({ PI_LLM_CONFIG_PATH: secretPath });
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

      // GET /v1/llm-config never returns plaintext key
      const getText = await (await fetch(`${base}/v1/llm-config`, { headers })).text();
      assert(!getText.includes(testSecret));
      assert.equal(JSON.parse(getText).model, 'mock-gpt-v2');

      // /v1/status and /v1/runtimes reflect Pi ready + custom model immediately
      const statusJson: any = await (await fetch(`${base}/v1/status`, { headers })).json();
      const piRuntime = statusJson.runtimes.find((r: any) => r.id === 'pi');
      assert.equal(piRuntime.available, true);
      assert.equal(piRuntime.model, 'mock-gpt-v2');
      assert.match(piRuntime.detail, /mock-gpt-v2/);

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
      assert(typeof testOkJson.latency_ms === 'number' && testOkJson.latency_ms >= 0);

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

      // Real Spec v2.0 planning via custom registered provider against local mock OpenAI server
      mode = 'plan-v2';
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
      await new Promise<void>((resolve, reject) => server.close(err => (err ? reject(err) : resolve())));
      await rm(dir, { recursive: true, force: true });
    }
  });
});

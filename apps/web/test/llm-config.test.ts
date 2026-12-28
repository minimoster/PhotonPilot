import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dirname, join, resolve } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { renderToStaticMarkup } from 'react-dom/server';
import { createElement } from 'react';
import { isFileServingAllowed, resolveConfig } from 'vite';
import {
  buildLLMTestPayload,
  buildLLMUpdatePayload,
  didLLMEndpointChange,
  EnvironmentDialog,
  normalizeLLMEndpoint,
  runGuardedLLMProbe,
  TokenDialog,
  validateLLMForm,
} from '../src/components/Dialogs';
import type { LLMConfigTestResult } from '../src/types';

const webRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repoRoot = resolve(webRoot, '../..');

test('Vite server.fs denies .data, secret config files, temp files, and out-of-repo default secret path', async () => {
  const config = await resolveConfig(
    { configFile: join(webRoot, 'vite.config.ts'), root: webRoot },
    'serve',
  );
  const outOfRepoDefault = process.platform === 'win32'
    ? join(process.env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local'), 'PhotonPilot', 'llm-config.json')
    : join(process.env.XDG_CONFIG_HOME || join(homedir(), '.config'), 'photonpilot', 'llm-config.json');

  const blockedPaths = [
    outOfRepoDefault,
    join(repoRoot, '.data', 'llm-secret.json'),
    join(repoRoot, '.data', 'llm-config.json'),
    join(repoRoot, '.data', 'control-plane', 'state.json'),
    join(repoRoot, 'llm-config.json'),
    join(repoRoot, 'llm-config.json.deadbeef.tmp'),
    join(webRoot, 'llm-config.json'),
    join(webRoot, 'llm-secret.json'),
    join(webRoot, 'custom.secret.json'),
    join(webRoot, 'foo.tmp'),
  ];
  for (const target of blockedPaths) {
    const posixPath = target.replace(/\\/g, '/');
    assert.equal(
      isFileServingAllowed(config, posixPath),
      false,
      `Expected Vite to deny serving ${posixPath}`,
    );
  }
  // Sanity check: normal source file inside apps/web remains allowed
  assert.equal(
    isFileServingAllowed(config, join(webRoot, 'src', 'App.tsx').replace(/\\/g, '/')),
    true,
  );
});

test('validateLLMForm enforces http(s) URL, query/fragment ban, credentials, control chars, and Unicode/byte limits', () => {
  assert.equal(validateLLMForm({ baseUrl: 'https://api.openai.com/v1', protocol: 'openai-completions', model: 'gpt-4o-mini' }), null);
  assert.equal(validateLLMForm({ baseUrl: 'http://127.0.0.1:11434/v1', protocol: 'anthropic-messages', model: 'claude-sonnet' }), null);
  assert.equal(validateLLMForm({ baseUrl: 'https://api.openai.com/v1', protocol: 'openai-completions', model: '模型-v2', apiKey: 'sk-ok-1234' }), null);
  assert.equal(validateLLMForm({ baseUrl: 'https://api.openai.com/v1', protocol: 'openai-completions', model: '🚀'.repeat(200), apiKey: 'sk-1' }), null);
  assert.match(validateLLMForm({ baseUrl: '', protocol: 'openai-completions', model: 'm' }) ?? '', /Base URL/);
  assert.match(validateLLMForm({ baseUrl: 'ftp://example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /http/);
  assert.match(validateLLMForm({ baseUrl: 'https://user:pass@api.example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /凭据/);
  assert.match(validateLLMForm({ baseUrl: 'https://@api.example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /凭据/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1?api_key=sk-secret', protocol: 'openai-completions', model: 'm' }) ?? '', /查询参数/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1#token=sk-secret', protocol: 'openai-completions', model: 'm' }) ?? '', /片段/);
  assert.match(validateLLMForm({ baseUrl: '\u0085https://api.example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /控制字符/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1\u0085', protocol: 'openai-completions', model: 'm' }) ?? '', /控制字符/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/' + 'a'.repeat(2040), protocol: 'openai-completions', model: 'm' }) ?? '', /2048/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'bad-proto', model: 'm' }) ?? '', /协议/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: '   ' }) ?? '', /模型/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: 'a'.repeat(257) }) ?? '', /模型/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: '光'.repeat(342) }) ?? '', /模型/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: '\u0085model' }) ?? '', /模型/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: 'bad\u009fmodel' }) ?? '', /模型/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: 'm', apiKey: 'abc' }) ?? '', /API Key/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: 'm', apiKey: '\u0085sk-valid' }) ?? '', /API Key/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: 'm', apiKey: 'sk-\u007f-bad' }) ?? '', /API Key/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: 'm', apiKey: 'k'.repeat(4097) }) ?? '', /API Key/);
});

test('normalizeLLMEndpoint and didLLMEndpointChange detect substantive endpoint/protocol switches for draft key clearing', () => {
  assert.equal(
    normalizeLLMEndpoint('https://API.Example.com:443/v1/', 'openai-completions'),
    normalizeLLMEndpoint('https://api.example.com/v1', 'openai-completions'),
  );
  assert.equal(
    didLLMEndpointChange(
      { baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions' },
      { baseUrl: 'https://API.example.com:443/v1/', protocol: 'openai-completions' },
    ),
    false,
  );
  assert.equal(
    didLLMEndpointChange(
      { baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions' },
      { baseUrl: 'https://other.example.com/v1', protocol: 'openai-completions' },
    ),
    true,
  );
  assert.equal(
    didLLMEndpointChange(
      { baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions' },
      { baseUrl: 'https://api.example.com/v1', protocol: 'anthropic-messages' },
    ),
    true,
  );
  assert.notEqual(
    normalizeLLMEndpoint('https://api.example.com/v1', 'openai-completions'),
    normalizeLLMEndpoint('https://api.example.com/v1', 'anthropic-messages'),
  );
  assert.notEqual(
    normalizeLLMEndpoint('https://api.example.com/v1', 'openai-completions'),
    normalizeLLMEndpoint('https://other.example.com/v1', 'openai-completions'),
  );
});

test('runGuardedLLMProbe discards stale responses when form revision changes, newer probe starts, or dialog unmounts', async () => {
  const okResult: LLMConfigTestResult = { ok: true, latency_ms: 42, model: 'gpt-4o', message: '连接成功' };

  // 1. Current revision & sequence -> applies result and clears testing
  {
    const state = { mounted: true, seq: 1, revision: 3 };
    const results: LLMConfigTestResult[] = [];
    const errors: string[] = [];
    let doneCount = 0;
    const p = Promise.withResolvers<LLMConfigTestResult>();
    const pending = runGuardedLLMProbe(p.promise, 1, 3, () => state, r => results.push(r), e => errors.push(e), () => doneCount++);
    p.resolve(okResult);
    assert.equal(await pending, true);
    assert.deepEqual(results, [okResult]);
    assert.deepEqual(errors, []);
    assert.equal(doneCount, 1);
  }

  // 2. Form edited while probe in flight -> discards late response, still releases testing flag for current seq
  {
    const state = { mounted: true, seq: 2, revision: 4 };
    const results: LLMConfigTestResult[] = [];
    const errors: string[] = [];
    let doneCount = 0;
    const p = Promise.withResolvers<LLMConfigTestResult>();
    const pending = runGuardedLLMProbe(p.promise, 2, 4, () => state, r => results.push(r), e => errors.push(e), () => doneCount++);
    state.revision = 5; // User modified base_url/model/api_key
    p.resolve(okResult);
    assert.equal(await pending, false);
    assert.deepEqual(results, []);
    assert.deepEqual(errors, []);
    assert.equal(doneCount, 1);
  }

  // 3. Superseded by newer probe seq -> discards stale error and does NOT prematurely clear testing flag
  {
    const state = { mounted: true, seq: 2, revision: 4 };
    const results: LLMConfigTestResult[] = [];
    const errors: string[] = [];
    let doneCount = 0;
    const p = Promise.withResolvers<LLMConfigTestResult>();
    const pending = runGuardedLLMProbe(p.promise, 2, 4, () => state, r => results.push(r), e => errors.push(e), () => doneCount++);
    state.seq = 3;
    p.reject(new Error('stale network failure'));
    assert.equal(await pending, false);
    assert.deepEqual(results, []);
    assert.deepEqual(errors, []);
    assert.equal(doneCount, 0);
  }

  // 4. Dialog unmounted -> discards response and does not update state
  {
    const state = { mounted: true, seq: 1, revision: 1 };
    const results: LLMConfigTestResult[] = [];
    let doneCount = 0;
    const p = Promise.withResolvers<LLMConfigTestResult>();
    const pending = runGuardedLLMProbe(p.promise, 1, 1, () => state, r => results.push(r), () => undefined, () => doneCount++);
    state.mounted = false;
    p.resolve(okResult);
    assert.equal(await pending, false);
    assert.deepEqual(results, []);
    assert.equal(doneCount, 0);
  }
});

test('buildLLMUpdatePayload and buildLLMTestPayload omit blank keys and handle clear_api_key', () => {
  assert.deepEqual(
    buildLLMUpdatePayload({
      baseUrl: ' https://api.openai.com/v1 ',
      protocol: 'openai-completions',
      model: ' gpt-4o-mini ',
      apiKey: '   ',
      clearApiKey: false,
    }),
    { base_url: 'https://api.openai.com/v1', protocol: 'openai-completions', model: 'gpt-4o-mini' },
  );

  assert.deepEqual(
    buildLLMUpdatePayload({
      baseUrl: 'https://api.openai.com/v1',
      protocol: 'openai-responses',
      model: 'gpt-4.1',
      apiKey: 'sk-test-key',
      clearApiKey: true,
    }),
    { base_url: 'https://api.openai.com/v1', protocol: 'openai-responses', model: 'gpt-4.1', clear_api_key: true },
  );

  assert.deepEqual(
    buildLLMTestPayload({
      baseUrl: 'https://api.openai.com/v1',
      protocol: 'google-generative-ai',
      model: 'gemini-2.5-pro',
      apiKey: '',
    }),
    { base_url: 'https://api.openai.com/v1', protocol: 'google-generative-ai', model: 'gemini-2.5-pro' },
  );
});

test('TokenDialog locks inputs and buttons during initial config load and EnvironmentDialog renders long model names', () => {
  const prevStorage = globalThis.sessionStorage;
  (globalThis as any).sessionStorage = { getItem: () => '', setItem: () => undefined, removeItem: () => undefined };
  try {
    const llmHtml = renderToStaticMarkup(createElement(TokenDialog, {
      initialTab: 'llm',
      onClose: () => undefined,
      onSaved: () => undefined,
    }));
    assert.match(llmHtml, /模型配置 \/ 自定义 LLM/);
    assert.match(llmHtml, /正在读取服务端配置/);
    assert.match(llmHtml, /openai-completions/);
    assert.match(llmHtml, /openai-responses/);
    assert.match(llmHtml, /anthropic-messages/);
    assert.match(llmHtml, /google-generative-ai/);
    assert.match(llmHtml, /测试连接/);
    assert.match(llmHtml, /保存配置/);
    // Initial loading state disables form controls & submit/test buttons to prevent GET overwrite race
    assert.match(llmHtml, /<input[^>]+type="url"[^>]+disabled=""/);
    assert.match(llmHtml, /<select[^>]+disabled=""/);
    assert.match(llmHtml, /<button[^>]+disabled=""[^>]*>.*测试连接/);
    assert.match(llmHtml, /<button[^>]+type="submit"[^>]+disabled=""/);
    // Native UTF-16 maxLength=256 is removed so Unicode code-point & UTF-8 byte validation governs
    assert.doesNotMatch(llmHtml, /maxLength="256"/i);

    const longModel = 'organization/super-long-custom-photonics-model-name-2026-v3-instruct-preview';
    const envHtml = renderToStaticMarkup(createElement(EnvironmentDialog, {
      runtimes: [
        { id: 'pi', name: 'Pi Agent Harness', available: true, model: longModel, detail: `已配置自定义 LLM（${longModel}）` },
        { id: 'demo', name: 'Demo', available: true, detail: 'fixture' },
      ],
      workers: [],
      onRefresh: () => undefined,
      onToken: () => undefined,
      onLLMConfig: () => undefined,
      onClose: () => undefined,
    }));
    assert.match(envHtml, new RegExp(longModel.replace(/\//g, '\\/')));
    assert.match(envHtml, /模型配置/);
  } finally {
    (globalThis as any).sessionStorage = prevStorage;
  }
});

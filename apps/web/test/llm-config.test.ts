import assert from 'node:assert/strict';
import { test } from 'node:test';
import { renderToStaticMarkup } from 'react-dom/server';
import { createElement } from 'react';
import {
  buildLLMTestPayload,
  buildLLMUpdatePayload,
  EnvironmentDialog,
  TokenDialog,
  validateLLMForm,
} from '../src/components/Dialogs';

test('validateLLMForm enforces http(s) URL, rejects embedded credentials, protocol allowlist, and model', () => {
  assert.equal(validateLLMForm({ baseUrl: 'https://api.openai.com/v1', protocol: 'openai-completions', model: 'gpt-4o-mini' }), null);
  assert.equal(validateLLMForm({ baseUrl: 'http://127.0.0.1:11434/v1', protocol: 'anthropic-messages', model: 'claude-sonnet' }), null);
  assert.match(validateLLMForm({ baseUrl: '', protocol: 'openai-completions', model: 'm' }) ?? '', /Base URL/);
  assert.match(validateLLMForm({ baseUrl: 'ftp://example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /http/);
  assert.match(validateLLMForm({ baseUrl: 'https://user:pass@api.example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /凭据/);
  assert.match(validateLLMForm({ baseUrl: 'https://@api.example.com/v1', protocol: 'openai-completions', model: 'm' }) ?? '', /凭据/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'bad-proto', model: 'm' }) ?? '', /协议/);
  assert.match(validateLLMForm({ baseUrl: 'https://api.example.com/v1', protocol: 'openai-completions', model: '   ' }) ?? '', /模型/);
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

test('TokenDialog renders custom LLM form with protocol options and EnvironmentDialog renders configured Pi model', () => {
  const prevStorage = globalThis.sessionStorage;
  (globalThis as any).sessionStorage = { getItem: () => '', setItem: () => undefined, removeItem: () => undefined };
  try {
    const llmHtml = renderToStaticMarkup(createElement(TokenDialog, {
      initialTab: 'llm',
      onClose: () => undefined,
      onSaved: () => undefined,
    }));
    assert.match(llmHtml, /模型配置 \/ 自定义 LLM/);
    assert.match(llmHtml, /openai-completions/);
    assert.match(llmHtml, /openai-responses/);
    assert.match(llmHtml, /anthropic-messages/);
    assert.match(llmHtml, /google-generative-ai/);
    assert.match(llmHtml, /测试连接/);
    assert.match(llmHtml, /保存配置/);

    const envHtml = renderToStaticMarkup(createElement(EnvironmentDialog, {
      runtimes: [
        { id: 'pi', name: 'Pi Agent Harness', available: true, model: 'custom-gpt-4o', detail: '已配置自定义 LLM（custom-gpt-4o）' },
        { id: 'demo', name: 'Demo', available: true, detail: 'fixture' },
      ],
      workers: [],
      onRefresh: () => undefined,
      onToken: () => undefined,
      onLLMConfig: () => undefined,
      onClose: () => undefined,
    }));
    assert.match(envHtml, /custom-gpt-4o/);
    assert.match(envHtml, /模型配置/);
  } finally {
    (globalThis as any).sessionStorage = prevStorage;
  }
});

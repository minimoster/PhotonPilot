import { HarnessError } from '../types.js';
import type { Env, PlannerAdapter, PlanRequest, RuntimeStatus } from '../types.js';
import { SYSTEM_PROMPT, buildPrompt } from '../prompt.js';
import { isolatedWorkspace, optionalImport, packageInstalled } from './common.js';
import { createDomainTools, createV2Tools } from '../domain-tools.js';
import {
  assertNoSecretInPayload,
  classifyProbeError,
  createSafeLLMFetch,
  CUSTOM_LLM_PROVIDER_ID,
  LLMConfigStore,
} from '../llm-config.js';
import type { LLMConfigTestResult, LLMProtocol, SafeFetchDeps, SafeLLMFetch } from '../llm-config.js';

function attachSafeFetch(modelRuntime: any, safeFetch: typeof fetch): void {
  const proto = Object.getPrototypeOf(modelRuntime);
  if (typeof proto?.streamSimple === 'function') {
    modelRuntime.streamSimple = function guardedStreamSimple(model: any, context: any, options?: any) {
      return proto.streamSimple.call(this, model, context, { ...options, fetch: safeFetch });
    };
  }
  if (typeof proto?.stream === 'function') {
    modelRuntime.stream = function guardedStream(model: any, context: any, options?: any) {
      return proto.stream.call(this, model, context, { ...options, fetch: safeFetch });
    };
  }
}

function registerCustomProvider(
  modelRuntime: any,
  providerId: string,
  baseUrl: string,
  protocol: LLMProtocol,
  modelId: string,
): void {
  modelRuntime.registerProvider(providerId, {
    name: 'Custom LLM',
    baseUrl,
    api: protocol,
    models: [
      {
        id: modelId,
        name: modelId,
        api: protocol,
        baseUrl,
        reasoning: false,
        input: ['text'],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 128000,
        maxTokens: 8192,
      },
    ],
  });
}

export class PiAdapter implements PlannerAdapter {
  id = 'pi' as const;
  readonly configStore: LLMConfigStore;
  private readonly safeFetchDeps: SafeFetchDeps | undefined;

  constructor(private env: Env, configStore?: LLMConfigStore, safeFetchDeps?: SafeFetchDeps) {
    this.configStore = configStore ?? new LLMConfigStore(env);
    this.safeFetchDeps = safeFetchDeps;
  }

  status(): RuntimeStatus {
    const securityErr = this.configStore.getSecurityError();
    if (securityErr) {
      return {
        id: this.id,
        name: 'Pi Agent Harness',
        available: false,
        detail: '本地 LLM 配置文件权限或链接校验未通过，已拒绝加载；请修复权限后重试。',
      };
    }
    const resolved = this.configStore.resolve();
    const installed = packageInstalled('@earendil-works/pi-coding-agent');
    if (!installed) {
      return {
        id: this.id,
        name: 'Pi Agent Harness',
        available: false,
        detail: '未安装 Pi SDK；运行 npm install 安装 optionalDependencies。',
      };
    }
    if (resolved.mode === 'custom') {
      return {
        id: this.id,
        name: 'Pi Agent Harness',
        available: true,
        model: resolved.model,
        protocol: resolved.protocol,
        detail: `已配置自定义 LLM（${resolved.model} · ${resolved.protocol}），首次请求或测试连接验证凭据。`,
      };
    }
    if (resolved.mode === 'builtin') {
      return {
        id: this.id,
        name: 'Pi Agent Harness',
        available: true,
        model: resolved.model,
        detail: `已配置 Pi 实验规划（${resolved.provider}/${resolved.model}），首次请求验证凭据。派生计划可读取父实验指标。`,
      };
    }
    return {
      id: this.id,
      name: 'Pi Agent Harness',
      available: false,
      detail: '未配置模型；可在设置中配置自定义 LLM，或设置 ENABLE_PI=1、PI_PROVIDER/PI_BASE_URL、PI_MODEL、PI_API_KEY。',
    };
  }

  async testConnection(rawInput: unknown, signal?: AbortSignal): Promise<LLMConfigTestResult> {
    const target = this.configStore.resolveTestTarget(rawInput);
    if (!packageInstalled('@earendil-works/pi-coding-agent')) {
      throw new HarnessError('RUNTIME_UNAVAILABLE', '未安装 Pi SDK；运行 npm install 安装 optionalDependencies。', 503);
    }
    const started = performance.now();
    const timeoutController = new AbortController();
    const timer = setTimeout(() => timeoutController.abort(), 20_000);
    const onExternalAbort = () => timeoutController.abort();
    signal?.addEventListener('abort', onExternalAbort, { once: true });
    if (signal?.aborted) timeoutController.abort();
    const safeFetch = createSafeLLMFetch(this.env, this.safeFetchDeps);
    try {
      return await isolatedWorkspace(async cwd => {
        const sdk = await optionalImport('@earendil-works/pi-coding-agent');
        timeoutController.signal.throwIfAborted();
        const modelRuntime = await sdk.ModelRuntime.create({
          authPath: `${cwd}/agent/auth.json`,
          modelsPath: null,
          allowModelNetwork: false,
          refreshOnCreate: false,
          signal: timeoutController.signal,
        });
        registerCustomProvider(modelRuntime, CUSTOM_LLM_PROVIDER_ID, target.baseUrl, target.protocol, target.model);
        attachSafeFetch(modelRuntime, safeFetch);
        await modelRuntime.setRuntimeApiKey(CUSTOM_LLM_PROVIDER_ID, target.apiKey, { signal: timeoutController.signal });
        const model = modelRuntime.getModel(CUSTOM_LLM_PROVIDER_ID, target.model);
        if (!model) {
          return {
            ok: false,
            latency_ms: Math.max(0, Math.round(performance.now() - started)),
            model: target.model,
            message: '无法注册自定义模型协议（MODEL_REGISTER_FAILED），请检查协议类型与模型名称。',
          };
        }
        const reply = await modelRuntime.completeSimple(
          model,
          {
            systemPrompt: 'Reply concisely.',
            messages: [{ role: 'user', content: 'Reply with OK.', timestamp: Date.now() }],
          },
          {
            signal: timeoutController.signal,
            maxTokens: 16,
            maxRetries: 0,
            timeoutMs: 20_000,
            fetch: safeFetch,
          },
        );
        const latency_ms = Math.max(0, Math.round(performance.now() - started));
        if (reply?.stopReason === 'error' || reply?.stopReason === 'aborted') {
          return {
            ok: false,
            latency_ms,
            model: target.model,
            // Never relay raw upstream error text to browsers; map to fixed local classification.
            message: classifyProbeError(reply.errorMessage || reply.stopReason),
          };
        }
        return {
          ok: true,
          latency_ms,
          model: target.model,
          message: '连接成功，模型已响应',
        };
      });
    } catch (error) {
      return {
        ok: false,
        latency_ms: Math.max(0, Math.round(performance.now() - started)),
        model: target.model,
        message: classifyProbeError(error),
      };
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener('abort', onExternalAbort);
      await safeFetch.close();
    }
  }

  async plan(request: PlanRequest, signal: AbortSignal): Promise<unknown> {
    const status = this.status();
    if (!status.available) throw new HarnessError('RUNTIME_UNAVAILABLE', status.detail, 503);
    const resolved = this.configStore.resolve();
    if (resolved.mode === 'none') throw new HarnessError('RUNTIME_UNAVAILABLE', status.detail, 503);
    return isolatedWorkspace(async cwd => {
      const sdk = await optionalImport('@earendil-works/pi-coding-agent');
      signal.throwIfAborted();
      let modelRuntime: any;
      let model: any;
      let safeFetch: SafeLLMFetch | undefined;
      if (resolved.mode === 'custom') {
        // Custom LLM skips remote builtin catalog refresh; only the configured custom endpoint is contacted.
        modelRuntime = await sdk.ModelRuntime.create({
          authPath: `${cwd}/agent/auth.json`,
          modelsPath: null,
          allowModelNetwork: false,
          refreshOnCreate: false,
          signal,
        });
        registerCustomProvider(modelRuntime, resolved.provider, resolved.baseUrl, resolved.protocol, resolved.model);
        safeFetch = createSafeLLMFetch(this.env, this.safeFetchDeps);
        attachSafeFetch(modelRuntime, safeFetch);
        await modelRuntime.setRuntimeApiKey(resolved.provider, resolved.apiKey, { signal });
        model = modelRuntime.getModel(resolved.provider, resolved.model);
      } else {
        modelRuntime = await sdk.ModelRuntime.create({
          authPath: `${cwd}/agent/auth.json`,
          modelsPath: `${cwd}/agent/models.json`,
          allowModelNetwork: false,
          signal,
        });
        await modelRuntime.setRuntimeApiKey(resolved.provider, resolved.apiKey, { signal });
        model = modelRuntime.getModel(resolved.provider, this.env.PI_MODEL?.trim() || resolved.model);
      }
      if (!model) throw new HarnessError('MODEL_UNAVAILABLE', 'PI_PROVIDER / PI_MODEL is not in the pinned Pi model registry', 503);
      const settingsManager = sdk.SettingsManager.inMemory({ compaction: { enabled: false }, retry: { enabled: false, provider: { maxRetries: 0 } }, cacheWarming: 'off' });
      // Host-owned resources: absolutely no discovery of user/project extensions,
      // skills, hooks, or MCP servers. Mirrors upstream's full-control SDK example.
      const loader = {
        getExtensions: () => ({ extensions: [], errors: [], runtime: sdk.createExtensionRuntime() }),
        getSkills: () => ({ skills: [], diagnostics: [] }),
        getPrompts: () => ({ prompts: [], diagnostics: [] }),
        getThemes: () => ({ themes: [], diagnostics: [] }),
        getAgentsFiles: () => ({ agentsFiles: [] }),
        getSystemPrompt: () => request.spec_version === '2.0' ? buildPrompt(request) : SYSTEM_PROMPT,
        getSystemPromptSource: () => undefined,
        getAppendSystemPrompt: () => [],
        getAppendSystemPromptSources: () => [],
        extendResources: () => {},
        reload: async () => {},
      };
      const domain = request.spec_version === '2.0' ? await createV2Tools(request, signal) : createDomainTools(request, signal);
      const toolNames = domain.tools.map(tool => tool.name);
      const stepLimit = request.spec_version === '2.0' ? 10 : request.frozen_spec ? 9 : request.parent_evidence ? 6 : 5;
      const { session, modelFallbackMessage } = await sdk.createAgentSession({
        cwd, agentDir: `${cwd}/agent`, model, modelRuntime,
        tools: toolNames, noTools: 'builtin',
        customTools: domain.tools.map(t => sdk.defineTool(t)), resourceLoader: loader,
        settingsManager, sessionManager: sdk.SessionManager.inMemory(cwd), thinkingLevel: 'off',
      });
      let output = '';
      let turns = 0;
      let toolCalls = 0;
      let violation = false;
      const abort = () => { void session.abort(); };
      signal.addEventListener('abort', abort, { once: true });
      const proposalTools = new Set(['propose_experiment', 'diagnose_and_propose_next', 'propose_next_experiment']);
      let pendingAttempts = new Map<string, number>();
      const unsubscribe = session.subscribe((event: any) => {
        if (event.type === 'tool_execution_start' && proposalTools.has(event.toolName) && event.toolCallId) {
          pendingAttempts.set(event.toolCallId, domain.corrections.count);
        }
        if (event.type === 'tool_execution_end') {
          if (proposalTools.has(event.toolName) && event.isError) {
            const before = event.toolCallId ? pendingAttempts.get(event.toolCallId) : undefined;
            if (event.toolCallId) pendingAttempts.delete(event.toolCallId);
            if (before !== undefined && domain.corrections.count === before && !domain.corrections.terminal) {
              domain.corrections.recordExternalError('Invalid tool arguments');
            }
          } else if (event.toolCallId) {
            pendingAttempts.delete(event.toolCallId);
          }
          if (domain.corrections.terminal) abort();
        }
        if ((event.type === 'tool_execution_start' && (++toolCalls > stepLimit || !toolNames.includes(event.toolName))) || (event.type === 'turn_start' && ++turns > stepLimit)) { violation = true; abort(); }
        if (event.type === 'message_update' && event.assistantMessageEvent?.type === 'text_delta') {
          output += event.assistantMessageEvent.delta;
          if (output.length > 100_000) { violation = true; abort(); }
        }
      });
      try {
        if (modelFallbackMessage) throw new HarnessError('MODEL_UNAVAILABLE', 'Pi attempted a model fallback; select an explicitly supported model', 503);
        signal.throwIfAborted();
        try { await session.prompt(buildPrompt(request)); }
        finally { if (domain.corrections.terminal) throw domain.corrections.terminal; }
        signal.throwIfAborted();
        if (violation) throw new HarnessError('TOOL_DENIED', 'Planner exceeded its domain-tools / output / turn budget', 502);
        const proposal = domain.result();
        assertNoSecretInPayload(proposal, [resolved.apiKey, this.env.PI_API_KEY, this.env.HARNESS_TOKEN]);
        return proposal;
      } finally {
        signal.removeEventListener('abort', abort); unsubscribe();
        await session.dispose();
        await safeFetch?.close();
      }
    });
  }
}

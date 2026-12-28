import { useEffect, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { BookOpen, Check, Cpu, Download, FileText, FlaskConical, GitCompareArrows, KeyRound, LoaderCircle, Plus, PlugZap, Sparkles, Trash2, Upload, X } from 'lucide-react';
import type { Asset, LLMConfigSummary, LLMConfigTestInput, LLMConfigTestResult, LLMConfigUpdate, LLMProtocol, Run, RuntimeStatus, WorkerStatus } from '../types';
import { asText, engineShortLabel, isSpecV2, isWorkerOnline, LLM_PROTOCOLS, normalizedProvenance, stringItems } from '../types';
import { api, getToken, post, put, setToken } from '../api';
import { formatBytes, formatTime, StatusBadge } from './RunStatus';

export const exampleRequest = '比较 1.35、1.5、1.75、2 μm 四种 MZI 干涉臂宽度。干涉臂长 200 μm，波段 1500–1600 nm，TE0 输入。分别计算名义和单臂 ±10 nm 工况，保持名义驱动不变。名义最低对比度目标 30 dB，最大对比度变化不超过 5 dB，名义插损不超过 1 dB。';

export function Modal({ title, subtitle, onClose, children, wide = false }: { title: string; subtitle?: string; onClose: () => void; children: ReactNode; wide?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
    const element = ref.current;
    if (element && !element.open) element.showModal();
    return () => { if (element?.open) element.close(); if (previous?.isConnected) previous.focus(); };
  }, []);
  return <dialog ref={ref} className={'modal' + (wide ? ' modal-wide' : '')} aria-label={title} onCancel={event => { event.preventDefault(); onClose(); }} onClick={event => { if (event.target === ref.current) onClose(); }}><div className="modal-inner"><header className="modal-heading"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div><button className="icon-button" onClick={onClose} aria-label="关闭对话框"><X size={17} /></button></header>{children}</div></dialog>;
}

export function ProjectDialog({ onClose, onCreate }: { onClose: () => void; onCreate: (name: string, description: string) => Promise<void> }) {
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const locked = useRef(false);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (locked.current) return;
    locked.current = true; setBusy(true); setError('');
    try { await onCreate(name.trim(), description.trim()); onClose(); }
    catch (e) { setError(e instanceof Error ? e.message : '创建失败'); }
    finally { locked.current = false; setBusy(false); }
  };
  return <Modal title="新建研究项目" subtitle="资料、实验与派生记录共享同一个项目。" onClose={onClose}><form onSubmit={submit}><label className="field">项目名称<input autoFocus required maxLength={120} value={name} onChange={e => setName(e.target.value)} placeholder="例如：SOI 220nm MMI 与热光移相器研究" /></label><label className="field">项目说明 <span>选填</span><textarea rows={3} maxLength={2000} value={description} onChange={e => setDescription(e.target.value)} placeholder="器件、研究目标与当前阶段" /></label>{error && <div className="form-error" role="alert">{error}</div>}<footer className="modal-actions"><button type="button" className="button" onClick={onClose}>取消</button><button className="button button-primary" disabled={busy || !name.trim()}>{busy ? <LoaderCircle size={14} className="spin" /> : <Plus size={14} />}创建项目</button></footer></form></Modal>;
}

const LLM_PROTOCOL_LABELS: Record<LLMProtocol, string> = {
  'openai-completions': 'OpenAI Chat Completions（默认）',
  'openai-responses': 'OpenAI Responses',
  'anthropic-messages': 'Anthropic Messages',
  'google-generative-ai': 'Google Generative AI',
};

const LLM_CONTROL_CHARS_RE = /[\u0000-\u001f\u007f-\u009f]/;
const LLM_MAX_BASE_URL_CHARS = 2048;
const LLM_MAX_BASE_URL_BYTES = 2048;
const LLM_MAX_MODEL_CHARS = 256;
const LLM_MAX_MODEL_BYTES = 1024;
const LLM_MIN_API_KEY_CHARS = 4;
const LLM_MAX_API_KEY_CHARS = 4096;
const LLM_MAX_API_KEY_BYTES = 4096;

function withinUnicodeAndByteLimit(value: string, maxChars: number, maxBytes: number): boolean {
  return Array.from(value).length <= maxChars && new TextEncoder().encode(value).length <= maxBytes;
}

export function normalizeLLMEndpoint(baseUrl: string, protocol: string): string | null {
  const trimmed = baseUrl.trim();
  if (!trimmed || !(LLM_PROTOCOLS as readonly string[]).includes(protocol)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    const normalizedPath = parsed.pathname.replace(/\/+$/, '') || '/';
    return `${protocol}|${parsed.origin.toLowerCase()}${normalizedPath}`;
  } catch {
    return null;
  }
}

export function didLLMEndpointChange(
  prev: { baseUrl: string; protocol: string },
  next: { baseUrl: string; protocol: string },
): boolean {
  if (prev.protocol !== next.protocol) return true;
  if (prev.baseUrl.trim() === next.baseUrl.trim()) return false;
  const prevNorm = normalizeLLMEndpoint(prev.baseUrl, prev.protocol);
  const nextNorm = normalizeLLMEndpoint(next.baseUrl, next.protocol);
  if (prevNorm && nextNorm && prevNorm === nextNorm) return false;
  return true;
}

export function validateLLMForm(input: { baseUrl: string; protocol: string; model: string; apiKey?: string }): string | null {
  if (LLM_CONTROL_CHARS_RE.test(input.baseUrl)) return '请求地址不能包含空格或控制字符。';
  const baseUrl = input.baseUrl.trim();
  if (!baseUrl) return '请填写请求地址（Base URL）。';
  if (!withinUnicodeAndByteLimit(baseUrl, LLM_MAX_BASE_URL_CHARS, LLM_MAX_BASE_URL_BYTES)) {
    return '请求地址长度不能超过 2048 字符 / 字节。';
  }
  if (/\s/.test(baseUrl)) return '请求地址不能包含空格或控制字符。';
  let parsed: URL;
  try {
    parsed = new URL(baseUrl);
  } catch {
    return '请求地址必须是合法的 http:// 或 https:// URL。';
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return '请求地址必须使用 http:// 或 https:// 协议。';
  if (parsed.search || parsed.hash || baseUrl.includes('?') || baseUrl.includes('#')) {
    return '请求地址不能包含查询参数（?）或片段（#）。';
  }
  const schemeSep = baseUrl.indexOf('://');
  const rest = baseUrl.slice(schemeSep + 3);
  const authEnd = rest.search(/[/?#]/);
  const authority = authEnd === -1 ? rest : rest.slice(0, authEnd);
  if (!parsed.hostname || parsed.username || parsed.password || authority.includes('@')) {
    return '请求地址不能包含内嵌凭据（username:password@）。';
  }
  if (!(LLM_PROTOCOLS as readonly string[]).includes(input.protocol)) return '不支持的协议类型。';
  if (LLM_CONTROL_CHARS_RE.test(input.model)) {
    return '请填写有效的模型名称（1–256 字符，不超过 1024 UTF-8 字节，无控制字符）。';
  }
  const model = input.model.trim();
  if (!model || !withinUnicodeAndByteLimit(model, LLM_MAX_MODEL_CHARS, LLM_MAX_MODEL_BYTES)) {
    return '请填写有效的模型名称（1–256 字符，不超过 1024 UTF-8 字节，无控制字符）。';
  }
  if (input.apiKey !== undefined && input.apiKey !== '') {
    if (LLM_CONTROL_CHARS_RE.test(input.apiKey)) {
      return 'API Key 包含非法控制字符或超过 4096 字符 / 字节上限。';
    }
    const key = input.apiKey.trim();
    if (key && (Array.from(key).length < LLM_MIN_API_KEY_CHARS || !withinUnicodeAndByteLimit(key, LLM_MAX_API_KEY_CHARS, LLM_MAX_API_KEY_BYTES))) {
      return 'API Key 长度须为 4–4096 字符（不超过 4096 字节）且不含控制字符。';
    }
  }
  return null;
}

export async function runGuardedLLMProbe(
  request: Promise<LLMConfigTestResult>,
  expectedSeq: number,
  expectedRevision: number,
  currentState: () => { mounted: boolean; seq: number; revision: number },
  onResult: (result: LLMConfigTestResult) => void,
  onError: (message: string) => void,
  onDone: () => void,
): Promise<boolean> {
  const isCurrent = () => {
    const state = currentState();
    return state.mounted && state.seq === expectedSeq && state.revision === expectedRevision;
  };
  try {
    const result = await request;
    if (!isCurrent()) return false;
    onResult(result);
    return true;
  } catch (err) {
    if (!isCurrent()) return false;
    onError(err instanceof Error ? err.message : '测试连接请求失败');
    return true;
  } finally {
    const state = currentState();
    if (state.mounted && state.seq === expectedSeq) onDone();
  }
}

export function buildLLMUpdatePayload(input: {
  baseUrl: string;
  protocol: LLMProtocol;
  model: string;
  apiKey: string;
  clearApiKey: boolean;
}): LLMConfigUpdate {
  const payload: LLMConfigUpdate = {
    base_url: input.baseUrl.trim(),
    protocol: input.protocol,
    model: input.model.trim(),
  };
  const key = input.apiKey.trim();
  if (input.clearApiKey) payload.clear_api_key = true;
  else if (key) payload.api_key = key;
  return payload;
}

export function buildLLMTestPayload(input: {
  baseUrl: string;
  protocol: LLMProtocol;
  model: string;
  apiKey: string;
}): LLMConfigTestInput {
  const payload: LLMConfigTestInput = {
    base_url: input.baseUrl.trim(),
    protocol: input.protocol,
    model: input.model.trim(),
  };
  const key = input.apiKey.trim();
  if (key) payload.api_key = key;
  return payload;
}

export function TokenDialog({
  onClose,
  onSaved,
  initialTab = 'token',
}: {
  onClose: () => void;
  onSaved: () => void;
  initialTab?: 'llm' | 'token';
}) {
  const [tab, setTab] = useState<'llm' | 'token'>(initialTab);
  const [tokenValue, setTokenValue] = useState(getToken());

  const [summary, setSummary] = useState<LLMConfigSummary | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [baseUrl, setBaseUrl] = useState('');
  const [protocol, setProtocol] = useState<LLMProtocol>('openai-completions');
  const [model, setModel] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [clearApiKey, setClearApiKey] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [llmError, setLlmError] = useState('');
  const [saveSuccess, setSaveSuccess] = useState('');
  const [probeResult, setProbeResult] = useState<LLMConfigTestResult | null>(null);

  const mountedRef = useRef(true);
  const formRevisionRef = useRef(0);
  const probeSeqRef = useRef(0);

  const markFormChanged = () => {
    formRevisionRef.current += 1;
    setSaveSuccess('');
    setLlmError('');
    setProbeResult(null);
  };

  useEffect(() => {
    mountedRef.current = true;
    let active = true;
    setLoadingConfig(true);
    setLlmError('');
    void api<LLMConfigSummary>('/settings/llm')
      .then(data => {
        if (!active) return;
        formRevisionRef.current += 1;
        setSummary(data);
        setBaseUrl(asText(data.base_url));
        setProtocol((LLM_PROTOCOLS as readonly string[]).includes(data.protocol) ? data.protocol : 'openai-completions');
        setModel(asText(data.model));
        setProbeResult(null);
      })
      .catch(err => {
        if (active) setLlmError(err instanceof Error ? err.message : '读取模型配置失败');
      })
      .finally(() => {
        if (active) setLoadingConfig(false);
      });
    return () => {
      active = false;
      mountedRef.current = false;
      setApiKey('');
    };
  }, []);

  const closeAndClear = () => {
    setApiKey('');
    onClose();
  };

  const savedEndpoint = summary?.has_api_key && summary.base_url
    ? normalizeLLMEndpoint(summary.base_url, summary.protocol)
    : null;
  const currentEndpoint = normalizeLLMEndpoint(baseUrl, protocol);
  const endpointChanged = Boolean(
    summary?.has_api_key && (
      !savedEndpoint ||
      (baseUrl.trim() !== '' && currentEndpoint !== savedEndpoint)
    ),
  );
  const needsEnvPersistKey = Boolean(
    summary?.source === 'env' && summary.has_api_key && !endpointChanged,
  );
  const inputsDisabled = loadingConfig || saving;

  const handleSaveLLM = async (event: FormEvent) => {
    event.preventDefault();
    if (loadingConfig || saving || testing) return;
    const errMsg = validateLLMForm({ baseUrl, protocol, model, apiKey });
    if (errMsg) { setLlmError(errMsg); return; }
    if (!apiKey.trim() && !clearApiKey) {
      if (endpointChanged) {
        setLlmError('请求地址或协议已变更，请重新输入新 API Key，或点击“清除密钥”。');
        return;
      }
      if (needsEnvPersistKey) {
        setLlmError('当前密钥来自服务端环境变量，首次保存至本地文件需重新输入 API Key，或点击“清除密钥”。');
        return;
      }
    }
    setSaving(true); setLlmError(''); setSaveSuccess('');
    try {
      const updated = await put<LLMConfigSummary>(
        '/settings/llm',
        buildLLMUpdatePayload({ baseUrl, protocol, model, apiKey, clearApiKey }),
      );
      if (!mountedRef.current) return;
      formRevisionRef.current += 1;
      setSummary(updated);
      setBaseUrl(updated.base_url);
      setProtocol(updated.protocol);
      setModel(updated.model);
      setApiKey('');
      setClearApiKey(false);
      setProbeResult(null);
      setSaveSuccess(updated.configured ? `已保存配置，当前模型：${updated.model}` : '配置已保存（未设置密钥，Pi 处于未就绪状态）');
      onSaved();
    } catch (err) {
      if (mountedRef.current) setLlmError(err instanceof Error ? err.message : '保存模型配置失败');
    } finally {
      if (mountedRef.current) setSaving(false);
    }
  };

  const handleTestLLM = async () => {
    if (loadingConfig || saving || testing) return;
    const errMsg = validateLLMForm({ baseUrl, protocol, model, apiKey });
    if (errMsg) { setLlmError(errMsg); return; }
    if (!apiKey.trim()) {
      if (endpointChanged) {
        setLlmError('请求地址或协议已变更，请重新输入新 API Key 后再测试连接。');
        return;
      }
      if (!summary?.has_api_key || clearApiKey) {
        setLlmError('请填写 API Key 后再测试连接。');
        return;
      }
    }
    const seq = ++probeSeqRef.current;
    const expectedRevision = formRevisionRef.current;
    setTesting(true); setLlmError(''); setProbeResult(null);
    await runGuardedLLMProbe(
      post<LLMConfigTestResult>(
        '/settings/llm/test',
        buildLLMTestPayload({ baseUrl, protocol, model, apiKey }),
      ),
      seq,
      expectedRevision,
      () => ({ mounted: mountedRef.current, seq: probeSeqRef.current, revision: formRevisionRef.current }),
      result => setProbeResult(result),
      message => setLlmError(message),
      () => setTesting(false),
    );
  };

  const sourceLabel = summary?.source === 'file' ? '本地受限机密文件' : summary?.source === 'env' ? '服务端环境变量' : '未配置';

  return <Modal
    title={tab === 'llm' ? '模型配置 / 自定义 LLM' : '连接设置'}
    subtitle={tab === 'llm' ? '密钥仅保存在服务端受限文件中，浏览器本地存储绝不保留明文密钥。' : '访问令牌只保存在当前浏览器会话。'}
    onClose={closeAndClear}
  >
    <div className="modal-tabs" role="tablist" aria-label="设置分类">
      <button type="button" role="tab" aria-selected={tab === 'llm'} className={tab === 'llm' ? 'active' : ''} onClick={() => setTab('llm')}>
        <Sparkles size={14} />模型配置
      </button>
      <button type="button" role="tab" aria-selected={tab === 'token'} className={tab === 'token' ? 'active' : ''} onClick={() => setTab('token')}>
        <KeyRound size={14} />控制面令牌
      </button>
    </div>

    {tab === 'llm' ? (
      <form onSubmit={e => void handleSaveLLM(e)} className="llm-config-form">
        <div className="llm-status-bar">
          <span className={'connection-label' + (summary?.configured ? ' online' : '')}>
            {loadingConfig ? '正在读取服务端配置…' : summary?.configured ? `已就绪 · ${summary.model}` : '未就绪'}
          </span>
          <small>来源：{sourceLabel}</small>
        </div>

        <label className="field">
          请求地址（Base URL）
          <input
            type="url"
            required
            disabled={inputsDisabled}
            autoComplete="off"
            value={baseUrl}
            onChange={e => {
              const nextUrl = e.target.value;
              if (apiKey && didLLMEndpointChange({ baseUrl, protocol }, { baseUrl: nextUrl, protocol })) {
                setApiKey('');
              }
              setBaseUrl(nextUrl);
              markFormChanged();
            }}
            placeholder="https://api.openai.com/v1"
          />
          <small>支持 OpenAI 官方、中转站或自建兼容地址（仅允许 http:// 或 https://，禁止内嵌凭据、查询参数与片段）。</small>
        </label>

        <label className="field">
          协议类型
          <select
            disabled={inputsDisabled}
            value={protocol}
            onChange={e => {
              const nextProtocol = e.target.value as LLMProtocol;
              if (apiKey && didLLMEndpointChange({ baseUrl, protocol }, { baseUrl, protocol: nextProtocol })) {
                setApiKey('');
              }
              setProtocol(nextProtocol);
              markFormChanged();
            }}
          >
            {LLM_PROTOCOLS.map(item => <option key={item} value={item}>{LLM_PROTOCOL_LABELS[item]}</option>)}
          </select>
        </label>

        <label className="field">
          模型名称（Model ID）
          <input
            type="text"
            required
            disabled={inputsDisabled}
            autoComplete="off"
            value={model}
            onChange={e => { setModel(e.target.value); markFormChanged(); }}
            placeholder="例如：gpt-4o-mini / claude-sonnet-4-5"
          />
        </label>

        <label className="field">
          API Key
          <input
            type="password"
            disabled={inputsDisabled}
            autoComplete="new-password"
            value={apiKey}
            onChange={e => {
              setApiKey(e.target.value);
              if (e.target.value) setClearApiKey(false);
              markFormChanged();
            }}
            placeholder={
              clearApiKey
                ? '已选择清除密钥'
                : endpointChanged
                  ? '请求地址或协议已变更，请重新输入新 API Key'
                  : needsEnvPersistKey
                    ? '首次保存到本地文件需重新输入 API Key（测试当前端点可留空）'
                    : summary?.has_api_key
                      ? `已保存（${summary.api_key_masked}），留空保持不变`
                      : '输入服务端模型 API Key'
            }
          />
          {endpointChanged && !clearApiKey && !apiKey.trim() && (
            <small className="llm-key-warn">请求地址或协议已变更，不会复用旧密钥，请重新输入新 API Key（或点击“清除密钥”）。</small>
          )}
          {needsEnvPersistKey && !clearApiKey && !apiKey.trim() && (
            <small className="llm-key-warn">当前密钥来自服务端环境变量，首次保存至本地受限文件需重新输入 API Key（或点击“清除密钥”）；直接测试当前端点可留空。</small>
          )}
          {summary?.has_api_key && (
            <div className="llm-key-meta">
              {clearApiKey ? (
                <>
                  <small className="llm-key-warn">保存后将清除已保存的密钥。</small>
                  <button type="button" className="text-button" disabled={inputsDisabled} onClick={() => { setClearApiKey(false); markFormChanged(); }}>撤销清除</button>
                </>
              ) : (
                <>
                  <small>
                    当前密钥：{summary.api_key_masked}
                    {endpointChanged ? '（端点变更后不复用）' : needsEnvPersistKey ? '（来自环境变量）' : '（留空保持不变）'}
                  </small>
                  <button type="button" className="text-button" disabled={inputsDisabled} onClick={() => { setClearApiKey(true); setApiKey(''); markFormChanged(); }}>
                    <Trash2 size={12} />清除密钥
                  </button>
                </>
              )}
            </div>
          )}
        </label>

        {llmError && <div className="form-error" role="alert">{llmError}</div>}
        {saveSuccess && <div className="llm-probe-result ok" role="status"><Check size={14} /><span>{saveSuccess}</span></div>}
        {probeResult && (
          <div className={'llm-probe-result ' + (probeResult.ok ? 'ok' : 'err')} role="status">
            <span>
              <strong>{probeResult.ok ? '连接正常' : '连接失败'}</strong> · {probeResult.latency_ms} ms · {probeResult.model}
              <br />
              {probeResult.message}
            </span>
          </div>
        )}

        <footer className="modal-actions">
          <button type="button" className="button" onClick={closeAndClear}>关闭</button>
          <button type="button" className="button" disabled={loadingConfig || testing || saving} onClick={() => void handleTestLLM()}>
            {testing ? <LoaderCircle size={14} className="spin" /> : <PlugZap size={14} />}测试连接
          </button>
          <button type="submit" className="button button-primary" disabled={loadingConfig || saving || testing}>
            {saving ? <LoaderCircle size={14} className="spin" /> : <Check size={14} />}保存配置
          </button>
        </footer>
      </form>
    ) : (
      <form onSubmit={event => { event.preventDefault(); setToken(tokenValue.trim()); onSaved(); closeAndClear(); }}>
        <label className="field">
          控制面 API 访问令牌
          <input autoFocus type="password" autoComplete="off" value={tokenValue} onChange={event => setTokenValue(event.target.value)} placeholder="本机开发模式可留空" />
        </label>
        <div className="notice">
          <KeyRound size={17} />
          <p>这里填写 API_TOKEN，仅保存在当前浏览器会话。自定义模型密钥请切换到上方「模型配置」在服务端保存。</p>
        </div>
        <footer className="modal-actions">
          <button type="button" className="button" onClick={closeAndClear}>取消</button>
          <button className="button button-primary"><Check size={14} />保存并重连</button>
        </footer>
      </form>
    )}
  </Modal>;
}

export function GuideDialog({ onClose }: { onClose: () => void }) {
  return <Modal title="工作台使用指南" subtitle="先规划，再确认；跨引擎全链路留痕。" onClose={onClose}>
    <div className="guide-content">
      <BookOpen size={25} />
      <h3>Spec v2.0 多引擎与 v1.0 兼容流程</h3>
      <ol>
        <li>在右侧 Pi 面板选择规范版本（<strong>Spec v2.0</strong> 支持 FDTD / MODE FDE / MODE EME / varFDTD / HEAT / INTERCONNECT 六大引擎与 5 类器件包；<strong>MZI v1.0</strong> 保留经典臂宽容差流程）。</li>
        <li>选择参数化构建材料栈（SOI 220 nm / SiN 400 nm）或上传匹配后缀的原生工程（<code>.fsp</code> / <code>.lms</code> / <code>.ldev</code> / <code>.icp</code>）。</li>
        <li>生成待审计划后，在审核卡中编辑候选参数表、工艺角点、白名单求解器设置与目标，确认后由 Go 排队执行。</li>
        <li>在画布查看 S 参数（dB / 线性 / 相位 / 群延时）、损耗预算分解、模式色散、热光与电路汇总、Pareto 权衡及两级诊断卡，并一键采纳建议派生下一轮待审实验。</li>
      </ol>
      <h3>复核外部光谱</h3>
      <p>打开左侧“光谱复核”，下载 MMI 或 MZI 示例 CSV。按表头填入线性功率，上传后可查看最差波长、缺失采样与数值门槛。复核只读取文件，不创建计算任务。</p>
      <h3>键盘与历史对比</h3>
      <p>Cmd / Ctrl + K 打开指令栏，Escape 关闭。按住 Cmd / Ctrl 点击另一项实验可设为比较基线；跨引擎或不同网格的运行仅展示参考，不计算非法差值。</p>
      <h3>科学诚实与结果来源</h3>
      <p>所有合成结果均明确标为 <code>analytic-demo</code> / <code>DEMO ONLY</code>；开源数值、外部导入与原生 Lumerical 结果保留 <code>needs_review</code> 直到完成独立物理收敛验证。物理门禁否决时仍保留原始光谱供排错，且不计入达标或 Pareto 最优。</p>
    </div>
    <footer className="modal-actions"><button className="button button-primary" onClick={onClose}>返回工作台</button></footer>
  </Modal>;
}

export function CompareDialog({ run, runs, compareID, onSelect, onClose }: { run: Run; runs: Run[]; compareID?: string; onSelect: (id: string) => void; onClose: () => void }) {
  const [query, setQuery] = useState('');
  const candidates = runs.filter(item => item.id !== run.id && (asText(item.title) + ' ' + asText(item.id)).toLowerCase().includes(query.toLowerCase()));
  return <Modal title="选择比较基线" subtitle={'当前实验：' + asText(run.title)} onClose={onClose}>
    <label className="field">查找实验<input autoFocus value={query} onChange={event => setQuery(event.target.value)} placeholder="实验名称或 ID" /></label>
    <div className="compare-options">
      {candidates.length ? candidates.map(item => {
        const tag = item.spec && isSpecV2(item.spec) ? `${engineShortLabel(item.spec.engine)} · ${asText(item.spec.device_pack)}` : 'MZI v1.0';
        const resultSummary = item.result ? (normalizedProvenance(item.result.provenance) ?? '来源未记录') : item.spec ? '计划已生成，暂无结果' : '等待计划';
        return <button className={'compare-option' + (compareID === item.id ? ' selected' : '')} key={item.id} onClick={() => { onSelect(item.id); onClose(); }}>
          <GitCompareArrows size={17} />
          <span><strong>{asText(item.title)}</strong><small>{tag} · {formatTime(asText(item.created_at), true)} · {resultSummary}</small></span>
          <StatusBadge status={item.status} />
        </button>;
      }) : <p className="empty-copy">{runs.length > 1 ? '没有匹配的实验。' : '至少需要两次实验。先从当前实验派生一个新版本。'}</p>}
    </div>
    <footer className="modal-actions">{compareID && <button className="button" onClick={() => { onSelect(''); onClose(); }}>退出比较</button>}<button className="button" onClick={onClose}>关闭</button></footer>
  </Modal>;
}

export function AssetsDialog({ assets, canUpload, busy, onUpload, onDownload, onClose }: { assets: Asset[]; canUpload: boolean; busy: boolean; onUpload: () => void; onDownload: (asset: Asset) => void; onClose: () => void }) {
  return <Modal title="项目资料与产物" subtitle="保存工程 (.fsp/.lms/.ldev/.icp)、跨引擎产物 (.sparam/.mat/.json) 与论文资料，记录 SHA-256 指纹。上限 256 MiB。" onClose={onClose} wide>
    <div className="asset-table">
      {assets.length ? assets.map(asset => <div className="asset-detail-row" key={asset.id}>
        <FileText size={19} />
        <div>
          <strong>{asText(asset.name)}</strong>
          <p>{formatBytes(asset.size)} · {asText(asset.kind) || 'file'}{asText(asset.run_id) ? ` · 产自 ${asText(asset.run_id)}` : ''} · {formatTime(asText(asset.created_at), true)}</p>
          <code title={asText(asset.sha256)}>SHA-256 {asText(asset.sha256)}</code>
        </div>
        <button className="icon-button" onClick={() => onDownload(asset)} aria-label={'下载 ' + asText(asset.name)}><Download size={16} /></button>
      </div>) : <div className="empty-copy">尚未上传资料。添加原生工程（.fsp/.lms/.ldev/.icp）或论文后，可以在实验规划时关联。</div>}
    </div>
    <footer className="modal-actions"><button className="button" onClick={onClose}>关闭</button><button className="button button-primary" onClick={onUpload} disabled={!canUpload || busy}><Upload size={14} />上传资料</button></footer>
  </Modal>;
}

export function EnvironmentDialog({ runtimes, workers, onRefresh, onToken, onLLMConfig, onClose }: { runtimes: RuntimeStatus[]; workers: WorkerStatus[]; onRefresh: () => void; onToken: () => void; onLLMConfig?: () => void; onClose: () => void }) {
  return <Modal title="执行环境" subtitle="规划能力与六大求解引擎执行器状态均来自控制面实时记录。" onClose={onClose} wide>
    <h3 className="dialog-section-label">规划</h3>
    <div className="environment-list">
      {(['pi', 'demo'] as const).map(id => {
        const item = runtimes.find(runtime => runtime.id === id);
        return <div className="environment-row" key={id}>
          <FlaskConical size={18} />
          <div>
            <strong>{id === 'pi' ? 'Pi Agent' : '离线演示模板'}{item?.model ? ` · ${item.model}` : ''}</strong>
            <p>{asText(item?.detail) || '尚未收到服务状态'}</p>
          </div>
          <span className={'connection-label' + (item?.available ? ' online' : '')}>{item?.available ? '可用' : '未就绪'}</span>
        </div>;
      })}
    </div>
    <h3 className="dialog-section-label">执行器与引擎能力</h3>
    <div className="environment-list">
      {workers.length ? workers.map(worker => <div className="environment-row" key={worker.id}>
        <Cpu size={19} />
        <div>
          <strong>{asText(worker.name)}</strong>
          <p>{worker.mode === 'demo' ? '离线/开源求解器' : 'Lumerical 原生执行器'} · {asText(worker.status)}<br />最后心跳 {formatTime(asText(worker.last_seen), true)}</p>
          {stringItems(worker.engines).length > 0 && <div className="worker-engine-tags">
            {stringItems(worker.engines).map(eng => <span key={eng} className="engine-tag">{engineShortLabel(eng)}</span>)}
          </div>}
        </div>
        <span className={'connection-label' + (isWorkerOnline(worker) ? ' online' : '')}>{isWorkerOnline(worker) ? '在线' : '离线'}</span>
      </div>) : <p className="empty-copy">没有执行器记录。启动本地 Worker 后会自动显示其注册的引擎能力列表。</p>}
    </div>
    <p className="environment-footnote">CPU、内存与商业许可证占用尚未接入。真实 Lumerical 求解需在授权工作站完成 M6 基线核验。</p>
    <footer className="modal-actions">
      {onLLMConfig && <button className="button" onClick={onLLMConfig}><Sparkles size={14} />模型配置</button>}
      <button className="button" onClick={onToken}><KeyRound size={14} />连接设置</button>
      <button className="button" onClick={onRefresh}>刷新状态</button>
      <button className="button button-primary" onClick={onClose}>完成</button>
    </footer>
  </Modal>;
}

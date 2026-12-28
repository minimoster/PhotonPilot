import { randomBytes } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { chmod, mkdir, open, rename, unlink } from 'node:fs/promises';
import { userInfo } from 'node:os';
import { dirname, resolve } from 'node:path';
import { HarnessError } from './types.js';
import type { Env } from './types.js';
import { enabled } from './adapters/common.js';

export const CUSTOM_LLM_PROVIDER_ID = 'custom-llm';
export const LLM_PROTOCOLS = [
  'openai-completions',
  'openai-responses',
  'anthropic-messages',
  'google-generative-ai',
] as const;
export type LLMProtocol = typeof LLM_PROTOCOLS[number];
export type LLMConfigSource = 'file' | 'env' | 'none';

export interface LLMConfigSummary {
  configured: boolean;
  source: LLMConfigSource;
  base_url: string;
  protocol: LLMProtocol;
  model: string;
  has_api_key: boolean;
  api_key_masked: string;
}

export interface LLMConfigUpdate {
  base_url: string;
  protocol: LLMProtocol;
  model: string;
  api_key?: string;
  clear_api_key?: boolean;
}

export interface LLMConfigTestInput {
  base_url?: string;
  protocol?: LLMProtocol;
  model?: string;
  api_key?: string;
}

export interface LLMConfigTestResult {
  ok: boolean;
  latency_ms: number;
  model: string;
  message: string;
}

export type ResolvedPiConfig =
  | { mode: 'none' }
  | { mode: 'builtin'; source: 'env'; provider: string; model: string; apiKey: string }
  | {
      mode: 'custom';
      source: 'file' | 'env';
      provider: string;
      baseUrl: string;
      protocol: LLMProtocol;
      model: string;
      apiKey: string;
    };

interface PersistedLLMConfig {
  version: 1;
  base_url: string;
  protocol: LLMProtocol;
  model: string;
  api_key: string;
  updated_at: string;
}

const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f]/;
const WHITESPACE_RE = /\s/;
const ALLOWED_UPDATE_KEYS = new Set(['base_url', 'protocol', 'model', 'api_key', 'clear_api_key']);
const ALLOWED_TEST_KEYS = new Set(['base_url', 'protocol', 'model', 'api_key']);

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function validateBaseUrl(raw: unknown): string {
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must be a string', 400);
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 2048 || CONTROL_CHARS_RE.test(trimmed) || WHITESPACE_RE.test(trimmed)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must be a valid HTTP(S) URL without control characters or whitespace', 400);
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must be a valid HTTP(S) URL', 400);
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must use http:// or https://', 400);
  }
  if (!parsed.hostname) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must include a valid host', 400);
  }
  // Reject both username:password@ and bare @ in authority.
  const schemeSep = trimmed.indexOf('://');
  const authorityEnd = trimmed.slice(schemeSep + 3).search(/[/?#]/);
  const authority = authorityEnd === -1 ? trimmed.slice(schemeSep + 3) : trimmed.slice(schemeSep + 3, schemeSep + 3 + authorityEnd);
  if (parsed.username || parsed.password || authority.includes('@')) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must not embed credentials', 400);
  }
  return trimmed;
}

export function validateProtocol(raw: unknown): LLMProtocol {
  if (raw === undefined || raw === '') return 'openai-completions';
  if (typeof raw !== 'string' || !(LLM_PROTOCOLS as readonly string[]).includes(raw)) {
    throw new HarnessError('INVALID_LLM_CONFIG', `protocol must be one of: ${LLM_PROTOCOLS.join(', ')}`, 400);
  }
  return raw as LLMProtocol;
}

export function validateModel(raw: unknown): string {
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'model must be a non-empty string', 400);
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 256 || CONTROL_CHARS_RE.test(trimmed)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'model must be 1–256 characters without control characters', 400);
  }
  return trimmed;
}

export function validateApiKey(raw: unknown): string {
  if (raw === undefined || raw === '') return '';
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'api_key must be a string', 400);
  const trimmed = raw.trim();
  if (trimmed.length > 4096 || CONTROL_CHARS_RE.test(trimmed)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'api_key contains invalid characters or exceeds length limit', 400);
  }
  return trimmed;
}

export function parseLLMConfigUpdate(raw: unknown): LLMConfigUpdate {
  if (!isPlainRecord(raw)) throw new HarnessError('INVALID_LLM_CONFIG', 'LLM configuration must be a JSON object', 400);
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_UPDATE_KEYS.has(key)) {
      throw new HarnessError('INVALID_LLM_CONFIG', `Unsupported configuration field: ${key}`, 400);
    }
  }
  if (raw.clear_api_key !== undefined && typeof raw.clear_api_key !== 'boolean') {
    throw new HarnessError('INVALID_LLM_CONFIG', 'clear_api_key must be a boolean', 400);
  }
  const base_url = validateBaseUrl(raw.base_url);
  const protocol = validateProtocol(raw.protocol);
  const model = validateModel(raw.model);
  const api_key = validateApiKey(raw.api_key);
  const clear_api_key = raw.clear_api_key === true;
  if (clear_api_key && api_key) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'Cannot provide api_key and clear_api_key simultaneously', 400);
  }
  return { base_url, protocol, model, ...(api_key ? { api_key } : {}), ...(clear_api_key ? { clear_api_key: true } : {}) };
}

export function parseLLMConfigTestInput(raw: unknown): LLMConfigTestInput {
  if (raw === undefined || raw === null) return {};
  if (!isPlainRecord(raw)) throw new HarnessError('INVALID_LLM_CONFIG', 'Test payload must be a JSON object', 400);
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_TEST_KEYS.has(key)) {
      throw new HarnessError('INVALID_LLM_CONFIG', `Unsupported test field: ${key}`, 400);
    }
  }
  const out: LLMConfigTestInput = {};
  if (raw.base_url !== undefined && raw.base_url !== '') out.base_url = validateBaseUrl(raw.base_url);
  if (raw.protocol !== undefined && raw.protocol !== '') out.protocol = validateProtocol(raw.protocol);
  if (raw.model !== undefined && raw.model !== '') out.model = validateModel(raw.model);
  if (raw.api_key !== undefined && raw.api_key !== '') out.api_key = validateApiKey(raw.api_key);
  return out;
}

export function maskApiKey(key: string): string {
  if (!key) return '';
  if (key.length <= 8) return '***';
  return `${key.slice(0, 3)}***${key.slice(-4)}`;
}

export function sanitizeLLMError(error: unknown, secrets: readonly (string | undefined)[] = []): string {
  let text = error instanceof Error ? error.message : typeof error === 'string' ? error : 'LLM request failed';
  for (const secret of secrets) {
    if (!secret) continue;
    text = text.split(secret).join('[REDACTED]');
    const encoded = encodeURIComponent(secret);
    if (encoded !== secret) text = text.split(encoded).join('[REDACTED]');
  }
  text = text
    .replace(/\bBearer\s+[A-Za-z0-9._~+/=-]+/gi, 'Bearer [REDACTED]')
    .replace(/\b(authorization|x-api-key|api[-_]?key)\s*[:=]\s*[^\s,;'"}\]]+/gi, '$1: [REDACTED]')
    .replace(/([?&](?:key|api_key|token)=)[^&\s]+/gi, '$1[REDACTED]')
    .replace(/\b(?:sk-[A-Za-z0-9_-]{6,}|AIza[A-Za-z0-9_-]{10,}|gh[pousr]_[A-Za-z0-9]{10,})\b/g, '[REDACTED]')
    .replace(/[\u0000-\u001f\u007f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!text) return '模型连通性探测失败，请检查请求地址、协议、模型名称与凭据。';
  return text.length > 240 ? `${text.slice(0, 237)}...` : text;
}

function tryReadPersisted(filePath: string): PersistedLLMConfig | undefined {
  if (!existsSync(filePath)) return undefined;
  try {
    const parsed = JSON.parse(readFileSync(filePath, 'utf8')) as Record<string, unknown>;
    if (!isPlainRecord(parsed)) return undefined;
    const base_url = validateBaseUrl(parsed.base_url);
    const protocol = validateProtocol(parsed.protocol);
    const model = validateModel(parsed.model);
    const api_key = validateApiKey(parsed.api_key);
    return {
      version: 1,
      base_url,
      protocol,
      model,
      api_key,
      updated_at: typeof parsed.updated_at === 'string' ? parsed.updated_at : new Date().toISOString(),
    };
  } catch {
    return undefined;
  }
}

function restrictWindowsPermissions(filePath: string): void {
  if (process.platform !== 'win32') return;
  try {
    const username = userInfo().username;
    if (!username) return;
    const principal = process.env.USERDOMAIN ? `${process.env.USERDOMAIN}\\${username}` : username;
    // Best-effort owner-only ACL; degrade safely if icacls is unavailable or domain principal format differs.
    const first = spawnSync('icacls', [filePath, '/inheritance:r', '/grant:r', `${principal}:F`], {
      stdio: 'ignore',
      shell: false,
      timeout: 5000,
    });
    if (first.status !== 0 && principal !== username) {
      spawnSync('icacls', [filePath, '/inheritance:r', '/grant:r', `${username}:F`], {
        stdio: 'ignore',
        shell: false,
        timeout: 5000,
      });
    }
  } catch {
    // Safe fallback on restricted Windows environments.
  }
}

async function atomicWriteSecretFile(filePath: string, data: PersistedLLMConfig): Promise<void> {
  const dir = dirname(filePath);
  await mkdir(dir, { recursive: true, mode: 0o700 });
  const tmpPath = `${filePath}.${randomBytes(8).toString('hex')}.tmp`;
  const payload = JSON.stringify(data, null, 2) + '\n';
  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    handle = await open(tmpPath, 'wx', 0o600);
    await handle.writeFile(payload, 'utf8');
    await handle.sync();
    await handle.close();
    handle = undefined;
    if (process.platform !== 'win32') await chmod(tmpPath, 0o600);
    await rename(tmpPath, filePath);
    if (process.platform !== 'win32') await chmod(filePath, 0o600);
    else restrictWindowsPermissions(filePath);
  } catch (error) {
    if (handle) await handle.close().catch(() => undefined);
    await unlink(tmpPath).catch(() => undefined);
    throw error;
  }
}

export class LLMConfigStore {
  readonly configPath: string | undefined;
  private saved: PersistedLLMConfig | undefined;

  constructor(private env: Env = process.env, configPath?: string) {
    this.configPath = configPath
      ?? (env.PI_LLM_CONFIG_PATH ? resolve(env.PI_LLM_CONFIG_PATH) : env === process.env ? resolve(process.cwd(), '.data/llm-secret.json') : undefined);
    if (this.configPath) {
      this.saved = tryReadPersisted(this.configPath);
    }
  }

  private resolveEnvCustom(): { baseUrl: string; protocol: LLMProtocol; model: string; apiKey: string } | undefined {
    if (!enabled(this.env, 'ENABLE_PI') || !this.env.PI_BASE_URL || !this.env.PI_MODEL || !this.env.PI_API_KEY) {
      return undefined;
    }
    try {
      return {
        baseUrl: validateBaseUrl(this.env.PI_BASE_URL),
        protocol: validateProtocol(this.env.PI_API_PROTOCOL),
        model: validateModel(this.env.PI_MODEL),
        apiKey: validateApiKey(this.env.PI_API_KEY),
      };
    } catch {
      return undefined;
    }
  }

  private resolveEnvBuiltin(): { provider: string; model: string; apiKey: string } | undefined {
    if (!enabled(this.env, 'ENABLE_PI') || this.env.PI_BASE_URL || !this.env.PI_PROVIDER || !this.env.PI_MODEL || !this.env.PI_API_KEY) {
      return undefined;
    }
    return {
      provider: this.env.PI_PROVIDER.trim(),
      model: this.env.PI_MODEL.trim(),
      apiKey: this.env.PI_API_KEY.trim(),
    };
  }

  resolve(): ResolvedPiConfig {
    if (this.saved) {
      if (!this.saved.api_key) return { mode: 'none' };
      return {
        mode: 'custom',
        source: 'file',
        provider: CUSTOM_LLM_PROVIDER_ID,
        baseUrl: this.saved.base_url,
        protocol: this.saved.protocol,
        model: this.saved.model,
        apiKey: this.saved.api_key,
      };
    }
    const envCustom = this.resolveEnvCustom();
    if (envCustom && envCustom.apiKey) {
      return {
        mode: 'custom',
        source: 'env',
        provider: CUSTOM_LLM_PROVIDER_ID,
        baseUrl: envCustom.baseUrl,
        protocol: envCustom.protocol,
        model: envCustom.model,
        apiKey: envCustom.apiKey,
      };
    }
    const envBuiltin = this.resolveEnvBuiltin();
    if (envBuiltin && envBuiltin.provider && envBuiltin.model && envBuiltin.apiKey) {
      return {
        mode: 'builtin',
        source: 'env',
        provider: envBuiltin.provider,
        model: envBuiltin.model,
        apiKey: envBuiltin.apiKey,
      };
    }
    return { mode: 'none' };
  }

  summary(): LLMConfigSummary {
    if (this.saved) {
      const hasKey = Boolean(this.saved.api_key);
      return {
        configured: hasKey && Boolean(this.saved.base_url && this.saved.model),
        source: 'file',
        base_url: this.saved.base_url,
        protocol: this.saved.protocol,
        model: this.saved.model,
        has_api_key: hasKey,
        api_key_masked: maskApiKey(this.saved.api_key),
      };
    }
    const envCustom = this.resolveEnvCustom();
    if (envCustom) {
      const hasKey = Boolean(envCustom.apiKey);
      return {
        configured: hasKey,
        source: 'env',
        base_url: envCustom.baseUrl,
        protocol: envCustom.protocol,
        model: envCustom.model,
        has_api_key: hasKey,
        api_key_masked: maskApiKey(envCustom.apiKey),
      };
    }
    const envBuiltin = this.resolveEnvBuiltin();
    if (envBuiltin) {
      const hasKey = Boolean(envBuiltin.apiKey);
      return {
        configured: hasKey,
        source: 'env',
        base_url: '',
        protocol: 'openai-completions',
        model: envBuiltin.model,
        has_api_key: hasKey,
        api_key_masked: maskApiKey(envBuiltin.apiKey),
      };
    }
    return {
      configured: false,
      source: 'none',
      base_url: '',
      protocol: 'openai-completions',
      model: '',
      has_api_key: false,
      api_key_masked: '',
    };
  }

  async update(raw: unknown): Promise<LLMConfigSummary> {
    const input = parseLLMConfigUpdate(raw);
    const api_key = input.clear_api_key
      ? ''
      : input.api_key
        ? input.api_key
        : (this.saved?.api_key ?? '');
    const record: PersistedLLMConfig = {
      version: 1,
      base_url: input.base_url,
      protocol: input.protocol,
      model: input.model,
      api_key,
      updated_at: new Date().toISOString(),
    };
    if (this.configPath) {
      try {
        await atomicWriteSecretFile(this.configPath, record);
      } catch {
        throw new HarnessError('CONFIG_PERSIST_FAILED', 'Could not persist LLM configuration securely', 500);
      }
    }
    this.saved = record;
    return this.summary();
  }

  resolveTestTarget(raw: unknown): { baseUrl: string; protocol: LLMProtocol; model: string; apiKey: string } {
    const input = parseLLMConfigTestInput(raw);
    const active = this.saved
      ? { baseUrl: this.saved.base_url, protocol: this.saved.protocol, model: this.saved.model, apiKey: this.saved.api_key }
      : this.resolveEnvCustom();
    const baseUrl = input.base_url ?? active?.baseUrl ?? '';
    const protocol = input.protocol ?? active?.protocol ?? 'openai-completions';
    const model = input.model ?? active?.model ?? '';
    const apiKey = input.api_key ?? active?.apiKey ?? '';
    if (!baseUrl) throw new HarnessError('INVALID_LLM_CONFIG', 'base_url is required for connection test', 400);
    if (!model) throw new HarnessError('INVALID_LLM_CONFIG', 'model is required for connection test', 400);
    if (!apiKey) throw new HarnessError('MISSING_API_KEY', 'API Key is required for connection test', 400);
    return { baseUrl: validateBaseUrl(baseUrl), protocol: validateProtocol(protocol), model: validateModel(model), apiKey };
  }
}

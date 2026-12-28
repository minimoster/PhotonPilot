import { randomBytes } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { lookup as dnsLookup } from 'node:dns/promises';
import { existsSync, readFileSync } from 'node:fs';
import { chmod, mkdir, open, rename, unlink } from 'node:fs/promises';
import { isIP } from 'node:net';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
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

export const MAX_BASE_URL_CHARS = 2048;
export const MAX_BASE_URL_BYTES = 2048;
export const MAX_MODEL_CHARS = 256;
export const MAX_MODEL_BYTES = 1024;
export const MAX_API_KEY_CHARS = 4096;
export const MAX_API_KEY_BYTES = 4096;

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

export interface WindowsAclExecResult {
  status: number | null;
  stdout: string;
  stderr: string;
  error?: Error | undefined;
}

export interface WindowsAclRunner {
  platform?: NodeJS.Platform;
  exec: (command: string, args: string[]) => WindowsAclExecResult;
}

export interface LLMConfigStoreOptions {
  configPath?: string;
  windowsAclRunner?: WindowsAclRunner;
}

export interface SafeFetchDeps {
  baseFetch?: typeof fetch;
  lookup?: (hostname: string) => Promise<Array<{ address: string; family?: number }>>;
}

interface PersistedLLMConfig {
  version: 1;
  base_url: string;
  protocol: LLMProtocol;
  model: string;
  api_key: string;
  updated_at: string;
}

// Matches Go's unicode.IsControl (C0, DEL, C1).
const CONTROL_CHARS_RE = /[\u0000-\u001f\u007f-\u009f]/;
const WHITESPACE_RE = /\s/;
const ALLOWED_UPDATE_KEYS = new Set(['base_url', 'protocol', 'model', 'api_key', 'clear_api_key']);
const ALLOWED_TEST_KEYS = new Set(['base_url', 'protocol', 'model', 'api_key']);
const BLOCKED_METADATA_HOSTS = new Set([
  'metadata.google.internal',
  'metadata.goog',
  'metadata.azure.internal',
  'instance-data',
]);
const BLOCKED_NON_LOOPBACK_PORTS = new Set([2375, 2376, 3306, 5432, 6379, 11211, 27017]);
const WELL_KNOWN_REMOVE_SIDS = [
  'S-1-1-0',       // Everyone
  'S-1-5-11',      // Authenticated Users
  'S-1-5-32-545',  // BUILTIN\Users
  'S-1-5-18',      // NT AUTHORITY\SYSTEM
  'S-1-5-32-544',  // BUILTIN\Administrators
] as const;

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function withinUnicodeAndByteLimit(value: string, maxChars: number, maxBytes: number): boolean {
  return Array.from(value).length <= maxChars && Buffer.byteLength(value, 'utf8') <= maxBytes;
}

export function defaultLLMConfigPath(env: Env = process.env, platform: NodeJS.Platform = process.platform): string {
  if (platform === 'win32') {
    const base = env.LOCALAPPDATA?.trim() || join(homedir(), 'AppData', 'Local');
    return resolve(join(base, 'PhotonPilot', 'llm-config.json'));
  }
  const base = env.XDG_CONFIG_HOME?.trim() || join(homedir(), '.config');
  return resolve(join(base, 'photonpilot', 'llm-config.json'));
}

export function isPrivateLLMHostsAllowed(env: Env = process.env): boolean {
  return enabled(env, 'PI_ALLOW_PRIVATE_LLM_HOSTS');
}

function parseIPv4Octets(ip: string): [number, number, number, number] | null {
  const parts = ip.split('.');
  if (parts.length !== 4) return null;
  const nums: number[] = [];
  for (const part of parts) {
    if (!/^\d+$/.test(part)) return null;
    const n = Number(part);
    if (!Number.isInteger(n) || n < 0 || n > 255) return null;
    nums.push(n);
  }
  return [nums[0]!, nums[1]!, nums[2]!, nums[3]!];
}

function expandIPv6Groups(raw: string): number[] | null {
  let addr = raw.toLowerCase();
  const zoneIdx = addr.indexOf('%');
  if (zoneIdx >= 0) addr = addr.slice(0, zoneIdx);
  // Handle trailing embedded IPv4 (e.g. ::ffff:127.0.0.1)
  const lastColon = addr.lastIndexOf(':');
  if (lastColon >= 0 && addr.slice(lastColon + 1).includes('.')) {
    const v4 = parseIPv4Octets(addr.slice(lastColon + 1));
    if (!v4) return null;
    const hi = ((v4[0] << 8) | v4[1]).toString(16);
    const lo = ((v4[2] << 8) | v4[3]).toString(16);
    addr = `${addr.slice(0, lastColon + 1)}${hi}:${lo}`;
  }
  const halves = addr.split('::');
  if (halves.length > 2) return null;
  const left = halves[0] ? halves[0].split(':') : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(':') : [];
  if (halves.length === 1 && left.length !== 8) return null;
  const missing = 8 - (left.length + right.length);
  if (missing < 0) return null;
  const full = halves.length === 2 ? [...left, ...Array<string>(missing).fill('0'), ...right] : left;
  if (full.length !== 8) return null;
  const groups: number[] = [];
  for (const g of full) {
    if (!/^[0-9a-f]{1,4}$/.test(g)) return null;
    groups.push(Number.parseInt(g, 16));
  }
  return groups;
}

type IPClassification = 'loopback' | 'blocked' | 'private' | 'public';

function classifyIPv4(octets: [number, number, number, number]): IPClassification {
  const [a, b, c, d] = octets;
  // Unspecified 0.0.0.0/8
  if (a === 0) return 'blocked';
  // Loopback 127.0.0.0/8
  if (a === 127) return 'loopback';
  // Link-local / Cloud IMDS 169.254.0.0/16 (includes 169.254.169.254)
  if (a === 169 && b === 254) return 'blocked';
  // Alibaba Cloud metadata 100.100.100.200
  if (a === 100 && b === 100 && c === 100 && d === 200) return 'blocked';
  // Multicast / Reserved / Broadcast 224.0.0.0/4..255.255.255.255
  if (a >= 224) return 'blocked';
  // RFC1918 + CGNAT 100.64.0.0/10
  if (a === 10) return 'private';
  if (a === 172 && b >= 16 && b <= 31) return 'private';
  if (a === 192 && b === 168) return 'private';
  if (a === 100 && b >= 64 && b <= 127) return 'private';
  return 'public';
}

export function classifyIPAddress(rawIp: string): IPClassification {
  const stripped = rawIp.trim().replace(/^\[|\]$/g, '');
  const version = isIP(stripped);
  if (version === 4) {
    const octets = parseIPv4Octets(stripped);
    return octets ? classifyIPv4(octets) : 'blocked';
  }
  if (version === 6) {
    const groups = expandIPv6Groups(stripped);
    if (!groups) return 'blocked';
    const [g0, g1, g2, g3, g4, g5, g6, g7] = groups as [number, number, number, number, number, number, number, number];
    // Unspecified ::
    if (groups.every(g => g === 0)) return 'blocked';
    // Loopback ::1
    if (g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0 && g6 === 0 && g7 === 1) return 'loopback';
    // IPv4-mapped ::ffff:0:0/96 or IPv4-compatible ::/96 or NAT64 64:ff9b::/96
    const isMapped = g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0xffff;
    const isCompat = g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0;
    const isNat64 = g0 === 0x0064 && g1 === 0xff9b && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0;
    if (isMapped || isCompat || isNat64) {
      return classifyIPv4([(g6 >> 8) & 0xff, g6 & 0xff, (g7 >> 8) & 0xff, g7 & 0xff]);
    }
    // AWS IPv6 IMDS fd00:ec2::254 (always blocked even when private hosts are allowed)
    if (g0 === 0xfd00 && g1 === 0x0ec2 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0 && g6 === 0 && g7 === 0x0254) {
      return 'blocked';
    }
    // Link-local fe80::/10
    if ((g0 & 0xffc0) === 0xfe80) return 'blocked';
    // Multicast ff00::/8
    if ((g0 & 0xff00) === 0xff00) return 'blocked';
    // Unique local fc00::/7
    if ((g0 & 0xfe00) === 0xfc00) return 'private';
    return 'public';
  }
  return 'blocked';
}

function normalizeHostForCheck(rawHostname: string): string {
  return rawHostname.trim().replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
}

export function isLoopbackHostname(rawHostname: string): boolean {
  const host = normalizeHostForCheck(rawHostname);
  if (host === 'localhost') return true;
  if (isIP(host)) return classifyIPAddress(host) === 'loopback';
  return false;
}

export function assertAllowedLLMTargetSync(parsed: URL, allowPrivate: boolean): void {
  const host = normalizeHostForCheck(parsed.hostname);
  if (!host || host.includes('..') || host.startsWith('-') || /[\s\\/@]/.test(host)) {
    throw new HarnessError('BLOCKED_LLM_TARGET', 'base_url host is invalid or disallowed', 400);
  }
  if (BLOCKED_METADATA_HOSTS.has(host) || host.endsWith('.metadata.google.internal')) {
    throw new HarnessError('BLOCKED_LLM_TARGET', 'Cloud metadata endpoints are blocked', 400);
  }
  const ipKind = isIP(host) ? classifyIPAddress(host) : null;
  const loopback = host === 'localhost' || ipKind === 'loopback';
  if (ipKind === 'blocked') {
    throw new HarnessError('BLOCKED_LLM_TARGET', 'Link-local, metadata, unspecified, or reserved IP targets are blocked', 400);
  }
  if (ipKind === 'private' && !allowPrivate) {
    throw new HarnessError('BLOCKED_LLM_TARGET', 'Private network LLM hosts are blocked unless PI_ALLOW_PRIVATE_LLM_HOSTS=1 is set', 400);
  }
  if (!loopback && parsed.port) {
    const port = Number(parsed.port);
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      throw new HarnessError('BLOCKED_LLM_TARGET', 'base_url port is invalid', 400);
    }
    if ((port < 1024 && port !== 80 && port !== 443) || BLOCKED_NON_LOOPBACK_PORTS.has(port)) {
      throw new HarnessError('BLOCKED_LLM_TARGET', `Non-HTTP target port ${port} is blocked for outbound LLM requests`, 400);
    }
  }
}

export function createSafeLLMFetch(env: Env = process.env, deps: SafeFetchDeps = {}): typeof fetch {
  const allowPrivate = isPrivateLLMHostsAllowed(env);
  const baseFetch = deps.baseFetch ?? globalThis.fetch;
  const resolveAddresses = deps.lookup ?? (async (hostname: string) => dnsLookup(hostname, { all: true }));

  return async function safeLLMFetch(input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]): Promise<Response> {
    const rawUrl = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    let parsed: URL;
    try {
      parsed = new URL(rawUrl);
    } catch {
      throw new HarnessError('BLOCKED_LLM_TARGET', 'Outbound LLM request URL is invalid', 400);
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new HarnessError('BLOCKED_LLM_TARGET', 'Outbound LLM requests must use http:// or https://', 400);
    }
    if (parsed.username || parsed.password) {
      throw new HarnessError('BLOCKED_LLM_TARGET', 'Outbound LLM requests must not embed credentials in URL', 400);
    }
    assertAllowedLLMTargetSync(parsed, allowPrivate);

    const host = normalizeHostForCheck(parsed.hostname);
    if (!isIP(host) && host !== 'localhost') {
      const addresses = await resolveAddresses(host);
      if (!addresses.length) {
        throw new HarnessError('BLOCKED_LLM_TARGET', 'Could not resolve LLM endpoint host', 502);
      }
      for (const entry of addresses) {
        const cls = classifyIPAddress(entry.address);
        // Non-localhost domains resolving to loopback are DNS rebinding targets.
        if (cls === 'blocked' || cls === 'loopback') {
          throw new HarnessError('BLOCKED_LLM_TARGET', 'LLM endpoint resolved to a blocked, loopback, or metadata IP address', 400);
        }
        if (cls === 'private' && !allowPrivate) {
          throw new HarnessError('BLOCKED_LLM_TARGET', 'LLM endpoint resolved to a private network IP (set PI_ALLOW_PRIVATE_LLM_HOSTS=1 to allow)', 400);
        }
      }
    }

    const nextInit: RequestInit = { ...init, redirect: 'manual' };
    const response = await baseFetch(input, nextInit);
    if (response.status >= 300 && response.status < 400) {
      void response.body?.cancel().catch(() => undefined);
      throw new HarnessError('REDIRECT_BLOCKED', `HTTP redirect (${response.status}) is blocked for LLM endpoints`, 502);
    }
    return response;
  };
}

export function validateBaseUrl(raw: unknown, options: { allowPrivate?: boolean } = {}): string {
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must be a string', 400);
  const trimmed = raw.trim();
  if (
    !trimmed ||
    !withinUnicodeAndByteLimit(trimmed, MAX_BASE_URL_CHARS, MAX_BASE_URL_BYTES) ||
    CONTROL_CHARS_RE.test(trimmed) ||
    WHITESPACE_RE.test(trimmed)
  ) {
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
  if (parsed.search !== '' || parsed.hash !== '' || trimmed.includes('?') || trimmed.includes('#')) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must not contain query parameters or fragments', 400);
  }
  // Reject both username:password@ and bare @ in authority.
  const schemeSep = trimmed.indexOf('://');
  const authorityEnd = trimmed.slice(schemeSep + 3).search(/[/?#]/);
  const authority = authorityEnd === -1 ? trimmed.slice(schemeSep + 3) : trimmed.slice(schemeSep + 3, schemeSep + 3 + authorityEnd);
  if (parsed.username || parsed.password || authority.includes('@')) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must not embed credentials', 400);
  }
  assertAllowedLLMTargetSync(parsed, options.allowPrivate ?? false);
  return trimmed;
}

export function normalizeLLMEndpoint(baseUrl: string, protocol: LLMProtocol): string {
  const parsed = new URL(baseUrl.trim());
  const normalizedPath = parsed.pathname.replace(/\/+$/, '') || '/';
  return `${protocol}|${parsed.origin.toLowerCase()}${normalizedPath}`;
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
  if (!trimmed || !withinUnicodeAndByteLimit(trimmed, MAX_MODEL_CHARS, MAX_MODEL_BYTES) || CONTROL_CHARS_RE.test(trimmed)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'model must be 1–256 characters (max 1024 UTF-8 bytes) without control characters', 400);
  }
  return trimmed;
}

export function validateApiKey(raw: unknown): string {
  if (raw === undefined || raw === '') return '';
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'api_key must be a string', 400);
  const trimmed = raw.trim();
  if (!withinUnicodeAndByteLimit(trimmed, MAX_API_KEY_CHARS, MAX_API_KEY_BYTES) || CONTROL_CHARS_RE.test(trimmed)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'api_key contains invalid characters or exceeds length limit', 400);
  }
  return trimmed;
}

export function parseLLMConfigUpdate(raw: unknown, options: { allowPrivate?: boolean } = {}): LLMConfigUpdate {
  if (!isPlainRecord(raw)) throw new HarnessError('INVALID_LLM_CONFIG', 'LLM configuration must be a JSON object', 400);
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_UPDATE_KEYS.has(key)) {
      throw new HarnessError('INVALID_LLM_CONFIG', `Unsupported configuration field: ${key}`, 400);
    }
  }
  if (raw.clear_api_key !== undefined && typeof raw.clear_api_key !== 'boolean') {
    throw new HarnessError('INVALID_LLM_CONFIG', 'clear_api_key must be a boolean', 400);
  }
  const base_url = validateBaseUrl(raw.base_url, options);
  const protocol = validateProtocol(raw.protocol);
  const model = validateModel(raw.model);
  const api_key = validateApiKey(raw.api_key);
  const clear_api_key = raw.clear_api_key === true;
  if (clear_api_key && api_key) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'Cannot provide api_key and clear_api_key simultaneously', 400);
  }
  return { base_url, protocol, model, ...(api_key ? { api_key } : {}), ...(clear_api_key ? { clear_api_key: true } : {}) };
}

export function parseLLMConfigTestInput(raw: unknown, options: { allowPrivate?: boolean } = {}): LLMConfigTestInput {
  if (raw === undefined || raw === null) return {};
  if (!isPlainRecord(raw)) throw new HarnessError('INVALID_LLM_CONFIG', 'Test payload must be a JSON object', 400);
  for (const key of Object.keys(raw)) {
    if (!ALLOWED_TEST_KEYS.has(key)) {
      throw new HarnessError('INVALID_LLM_CONFIG', `Unsupported test field: ${key}`, 400);
    }
  }
  const out: LLMConfigTestInput = {};
  if (raw.base_url !== undefined && raw.base_url !== '') out.base_url = validateBaseUrl(raw.base_url, options);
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
    .replace(/[\u0000-\u001f\u007f-\u009f]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!text) return '模型连通性探测失败，请检查请求地址、协议、模型名称与凭据。';
  return text.length > 240 ? `${text.slice(0, 237)}...` : text;
}

export function containsSecret(payload: unknown, secrets: readonly (string | undefined)[]): boolean {
  const needles: string[] = [];
  for (const secret of secrets) {
    if (!secret || secret.length < 4) continue;
    needles.push(secret);
    const encoded = encodeURIComponent(secret);
    if (encoded !== secret) needles.push(encoded);
  }
  if (!needles.length) return false;

  const hasNeedle = (text: string): boolean => needles.some(n => text.includes(n));
  const visited = new Set<unknown>();
  const walk = (node: unknown): boolean => {
    if (typeof node === 'string') return hasNeedle(node);
    if (!node || typeof node !== 'object') return false;
    if (visited.has(node)) return false;
    visited.add(node);
    if (Array.isArray(node)) {
      for (const item of node) {
        if (walk(item)) return true;
      }
      return false;
    }
    for (const [key, value] of Object.entries(node as Record<string, unknown>)) {
      if (hasNeedle(key) || walk(value)) return true;
    }
    return false;
  };
  if (walk(payload)) return true;
  try {
    const serialized = JSON.stringify(payload);
    if (serialized && hasNeedle(serialized)) return true;
  } catch {
    // Ignore unserializable values after recursive walk.
  }
  return false;
}

export function assertNoSecretInPayload(payload: unknown, secrets: readonly (string | undefined)[]): void {
  if (containsSecret(payload, secrets)) {
    throw new HarnessError('SECRET_LEAK_BLOCKED', 'Upstream model proposal echoed a protected credential and was rejected', 502);
  }
}

function tryReadPersisted(filePath: string, allowPrivate: boolean): PersistedLLMConfig | undefined {
  if (!existsSync(filePath)) return undefined;
  try {
    const parsed = JSON.parse(readFileSync(filePath, 'utf8')) as Record<string, unknown>;
    if (!isPlainRecord(parsed)) return undefined;
    const base_url = validateBaseUrl(parsed.base_url, { allowPrivate });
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

const defaultWindowsAclRunner: WindowsAclRunner = {
  exec(command: string, args: string[]): WindowsAclExecResult {
    const res = spawnSync(command, args, {
      encoding: 'utf8',
      shell: false,
      timeout: 5000,
    });
    return {
      status: res.status,
      stdout: res.stdout ?? '',
      stderr: res.stderr ?? '',
      error: res.error,
    };
  },
};

function parseWhoamiCsv(stdout: string): { account: string; sid: string } {
  const line = stdout
    .split(/\r?\n/)
    .map(l => l.trim())
    .find(Boolean);
  if (!line) throw new Error('Empty whoami output');
  const match = line.match(/^"([^"]+)","(S-\d+(?:-\d+)+)"$/);
  if (!match) throw new Error('Unable to parse Windows user SID from whoami output');
  return { account: match[1]!.trim(), sid: match[2]!.trim() };
}

function verifyWindowsOwnerOnlyAcl(filePath: string, account: string, sid: string, output: string): void {
  const lines = output.split(/\r?\n/);
  const aceLines: string[] = [];
  const prefix = filePath;
  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i]!;
    if (!rawLine.trim()) break;
    let entry = rawLine;
    if (i === 0 && entry.toLowerCase().startsWith(prefix.toLowerCase())) {
      entry = entry.slice(prefix.length);
    }
    const trimmed = entry.trim();
    if (trimmed) aceLines.push(trimmed);
  }
  if (aceLines.length !== 1) {
    throw new Error(`Expected exactly 1 owner ACE on secret file, found ${aceLines.length}`);
  }
  const ace = aceLines[0]!;
  if (ace.includes('(I)')) {
    throw new Error('Secret file still contains inherited Windows ACL entries');
  }
  const colonIdx = ace.lastIndexOf(':');
  if (colonIdx <= 0) throw new Error('Malformed icacls ACL entry');
  const principal = ace.slice(0, colonIdx).trim().toLowerCase();
  const perms = ace.slice(colonIdx + 1).trim();
  const expectedPrincipals = new Set([account.toLowerCase(), sid.toLowerCase(), `*${sid.toLowerCase()}`]);
  const shortAccount = account.includes('\\') ? account.slice(account.lastIndexOf('\\') + 1).toLowerCase() : account.toLowerCase();
  expectedPrincipals.add(shortAccount);
  if (!expectedPrincipals.has(principal)) {
    throw new Error('Secret file ACL principal does not match current user');
  }
  if (!perms.includes('(F)')) {
    throw new Error('Secret file ACL does not grant expected owner permission');
  }
}

function tightenWindowsPermissionsOrThrow(filePath: string, runner: WindowsAclRunner): void {
  const whoami = runner.exec('whoami', ['/user', '/fo', 'csv', '/nh']);
  if (whoami.error || whoami.status !== 0) {
    throw new Error('Failed to resolve current Windows user SID via whoami');
  }
  const { account, sid } = parseWhoamiCsv(whoami.stdout);

  const removeArgs: string[] = [];
  for (const wellKnown of WELL_KNOWN_REMOVE_SIDS) {
    if (wellKnown.toLowerCase() !== sid.toLowerCase()) {
      removeArgs.push('/remove:g', `*${wellKnown}`);
    }
  }
  const grant = runner.exec('icacls', [filePath, '/inheritance:r', ...removeArgs, '/grant:r', `*${sid}:(F)`]);
  if (grant.error || grant.status !== 0) {
    throw new Error('Failed to apply owner-only Windows ACL via icacls');
  }

  const verify = runner.exec('icacls', [filePath]);
  if (verify.error || verify.status !== 0) {
    throw new Error('Failed to verify Windows ACL via icacls');
  }
  verifyWindowsOwnerOnlyAcl(filePath, account, sid, verify.stdout);
}

export async function atomicWriteSecretFile(
  filePath: string,
  data: PersistedLLMConfig,
  aclRunner?: WindowsAclRunner,
): Promise<void> {
  const dir = dirname(filePath);
  await mkdir(dir, { recursive: true, mode: 0o700 });
  const tmpPath = `${filePath}.${randomBytes(8).toString('hex')}.tmp`;
  const payload = JSON.stringify(data, null, 2) + '\n';
  const runner = aclRunner ?? defaultWindowsAclRunner;
  const effectivePlatform = runner.platform ?? process.platform;

  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    // 1. Create an EMPTY temp file first so zero plaintext exists on disk before permissions are locked down.
    handle = await open(tmpPath, 'wx', 0o600);
    await handle.close();
    handle = undefined;

    // 2. Lock down permissions BEFORE writing any plaintext secret.
    if (effectivePlatform === 'win32') {
      tightenWindowsPermissionsOrThrow(tmpPath, runner);
    } else {
      await chmod(tmpPath, 0o600);
    }

    // 3. Open the already-restricted temp file in-place, write plaintext, fsync, and close.
    handle = await open(tmpPath, 'r+');
    await handle.writeFile(payload, 'utf8');
    await handle.sync();
    await handle.close();
    handle = undefined;

    // 4. Atomically replace target file (preserves explicit DACL/mode on same volume).
    await rename(tmpPath, filePath);
  } catch (error) {
    if (handle) await handle.close().catch(() => undefined);
    await unlink(tmpPath).catch(() => undefined);
    throw error;
  }
}

export class LLMConfigStore {
  readonly configPath: string | undefined;
  private readonly aclRunner: WindowsAclRunner | undefined;
  private saved: PersistedLLMConfig | undefined;

  constructor(private env: Env = process.env, configPathOrOptions?: string | LLMConfigStoreOptions) {
    const opts: LLMConfigStoreOptions = typeof configPathOrOptions === 'string'
      ? { configPath: configPathOrOptions }
      : (configPathOrOptions ?? {});
    this.aclRunner = opts.windowsAclRunner;
    this.configPath = opts.configPath
      ? resolve(opts.configPath)
      : env.PI_LLM_CONFIG_PATH?.trim()
        ? resolve(env.PI_LLM_CONFIG_PATH.trim())
        : env === process.env
          ? defaultLLMConfigPath(env)
          : undefined;
    if (this.configPath) {
      this.saved = tryReadPersisted(this.configPath, isPrivateLLMHostsAllowed(this.env));
    }
  }

  private allowPrivate(): boolean {
    return isPrivateLLMHostsAllowed(this.env);
  }

  private resolveEnvCustom(): { baseUrl: string; protocol: LLMProtocol; model: string; apiKey: string } | undefined {
    if (!enabled(this.env, 'ENABLE_PI') || !this.env.PI_BASE_URL || !this.env.PI_MODEL || !this.env.PI_API_KEY) {
      return undefined;
    }
    try {
      return {
        baseUrl: validateBaseUrl(this.env.PI_BASE_URL, { allowPrivate: this.allowPrivate() }),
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
    const input = parseLLMConfigUpdate(raw, { allowPrivate: this.allowPrivate() });
    const targetEndpoint = normalizeLLMEndpoint(input.base_url, input.protocol);

    let api_key = '';
    if (input.clear_api_key) {
      api_key = '';
    } else if (input.api_key) {
      api_key = input.api_key;
    } else if (this.saved) {
      if (this.saved.api_key) {
        const savedEndpoint = normalizeLLMEndpoint(this.saved.base_url, this.saved.protocol);
        if (savedEndpoint !== targetEndpoint) {
          throw new HarnessError(
            'API_KEY_REQUIRED_FOR_ENDPOINT',
            'Base URL or protocol changed; provide a new api_key or set clear_api_key: true',
            400,
          );
        }
        api_key = this.saved.api_key;
      }
    } else {
      const envCustom = this.resolveEnvCustom();
      const envBuiltin = this.resolveEnvBuiltin();
      if (envCustom?.apiKey) {
        const envEndpoint = normalizeLLMEndpoint(envCustom.baseUrl, envCustom.protocol);
        if (envEndpoint !== targetEndpoint) {
          throw new HarnessError(
            'API_KEY_REQUIRED_FOR_ENDPOINT',
            'Base URL or protocol changed; provide a new api_key or set clear_api_key: true',
            400,
          );
        }
        throw new HarnessError(
          'API_KEY_REQUIRED_FOR_PERSIST',
          'Current API key comes from environment variables; re-enter api_key to persist to the local file or set clear_api_key: true',
          400,
        );
      }
      if (envBuiltin?.apiKey) {
        throw new HarnessError(
          'API_KEY_REQUIRED_FOR_ENDPOINT',
          'Switching from environment provider to custom endpoint requires a new api_key or clear_api_key: true',
          400,
        );
      }
    }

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
        await atomicWriteSecretFile(this.configPath, record, this.aclRunner);
      } catch {
        throw new HarnessError('CONFIG_PERSIST_FAILED', 'Could not persist LLM configuration securely', 500);
      }
    }
    this.saved = record;
    return this.summary();
  }

  resolveTestTarget(raw: unknown): { baseUrl: string; protocol: LLMProtocol; model: string; apiKey: string } {
    const allowPrivate = this.allowPrivate();
    const input = parseLLMConfigTestInput(raw, { allowPrivate });
    const active = this.saved
      ? { baseUrl: this.saved.base_url, protocol: this.saved.protocol, model: this.saved.model, apiKey: this.saved.api_key }
      : this.resolveEnvCustom();
    const baseUrl = input.base_url ?? active?.baseUrl ?? '';
    const protocol = input.protocol ?? active?.protocol ?? 'openai-completions';
    const model = input.model ?? active?.model ?? '';
    if (!baseUrl) throw new HarnessError('INVALID_LLM_CONFIG', 'base_url is required for connection test', 400);
    if (!model) throw new HarnessError('INVALID_LLM_CONFIG', 'model is required for connection test', 400);
    const validatedUrl = validateBaseUrl(baseUrl, { allowPrivate });
    const validatedProtocol = validateProtocol(protocol);
    const validatedModel = validateModel(model);

    let apiKey = '';
    if (input.api_key) {
      apiKey = input.api_key;
    } else if (active?.apiKey) {
      const activeEndpoint = normalizeLLMEndpoint(active.baseUrl, active.protocol);
      const targetEndpoint = normalizeLLMEndpoint(validatedUrl, validatedProtocol);
      if (activeEndpoint !== targetEndpoint) {
        throw new HarnessError(
          'API_KEY_REQUIRED_FOR_ENDPOINT',
          'Base URL or protocol changed; provide api_key to test a different endpoint',
          400,
        );
      }
      apiKey = active.apiKey;
    }
    if (!apiKey) throw new HarnessError('MISSING_API_KEY', 'API Key is required for connection test', 400);
    return { baseUrl: validatedUrl, protocol: validatedProtocol, model: validatedModel, apiKey };
  }
}

import { randomBytes } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { lookup as dnsLookup } from 'node:dns/promises';
import { closeSync, constants as fsConstants, fstatSync, lstatSync, openSync, readFileSync, realpathSync } from 'node:fs';
import { lstat, mkdir, open, rename, unlink } from 'node:fs/promises';
import * as http from 'node:http';
import * as https from 'node:https';
import { isIP } from 'node:net';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, posix as pathPosix, resolve, win32 as pathWin32 } from 'node:path';
import { Readable } from 'node:stream';
import { fileURLToPath } from 'node:url';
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
export const MIN_API_KEY_CHARS = 4;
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
  exec: (command: string, args: string[], env?: NodeJS.ProcessEnv) => WindowsAclExecResult;
}

export interface LLMConfigStoreOptions {
  configPath?: string;
  windowsAclRunner?: WindowsAclRunner;
}

export interface SafeFetchDeps {
  baseFetch?: typeof fetch;
  lookup?: (hostname: string) => Promise<Array<{ address: string; family?: number }>>;
}

export type SafeLLMFetch = typeof fetch & {
  close: () => Promise<void>;
};

export interface PersistedLLMConfig {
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
const WINDOWS_FULL_CONTROL_MASK = 0x1f01ff;
const WINDOWS_GET_ACL_SCRIPT = [
  '$acl = [System.IO.File]::GetAccessControl($env:PP_ACL_TARGET)',
  '$rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) | ForEach-Object {',
  '  @{ sid = $_.IdentityReference.Value; type = $_.AccessControlType.ToString(); inherited = [bool]$_.IsInherited; rights = [int]$_.FileSystemRights }',
  '})',
  '@{ protected = [bool]$acl.AreAccessRulesProtected; rules = $rules } | ConvertTo-Json -Compress -Depth 4',
].join('; ');

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const WEB_ROOT = join(REPO_ROOT, 'apps', 'web');

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function withinUnicodeAndByteLimit(value: string, maxChars: number, maxBytes: number): boolean {
  return Array.from(value).length <= maxChars && Buffer.byteLength(value, 'utf8') <= maxBytes;
}

export function resolvePathThroughExistingAncestor(targetPath: string, platform: NodeJS.Platform = process.platform): string {
  const pathImpl = platform === 'win32' ? pathWin32 : pathPosix;
  const resolved = pathImpl.resolve(targetPath);
  if (platform !== process.platform) return resolved;

  let current = resolved;
  const tail: string[] = [];
  while (true) {
    try {
      const real = realpathSync(current);
      return tail.length ? pathImpl.join(real, ...tail) : real;
    } catch {
      const parent = pathImpl.dirname(current);
      if (parent === current) return resolved;
      tail.unshift(pathImpl.basename(current));
      current = parent;
    }
  }
}

export function isPathInsideRoot(candidatePath: string, rootPath: string, platform: NodeJS.Platform = process.platform): boolean {
  const pathImpl = platform === 'win32' ? pathWin32 : pathPosix;
  const normCandidate = resolvePathThroughExistingAncestor(candidatePath, platform);
  const normRoot = resolvePathThroughExistingAncestor(rootPath, platform);
  const compareCandidate = platform === 'win32' ? normCandidate.toLowerCase() : normCandidate;
  const compareRoot = platform === 'win32' ? normRoot.toLowerCase() : normRoot;
  const rel = pathImpl.relative(compareRoot, compareCandidate);
  return !(rel === '..' || rel.startsWith(`..${pathImpl.sep}`) || pathImpl.isAbsolute(rel));
}

function isAbsoluteForPlatform(rawPath: string, platform: NodeJS.Platform): boolean {
  if (platform === 'win32') return pathWin32.isAbsolute(rawPath);
  return rawPath.startsWith('/');
}

export function defaultLLMConfigPath(
  env: Env = process.env,
  platform: NodeJS.Platform = process.platform,
  forbiddenRoots: readonly string[] = [REPO_ROOT, WEB_ROOT, process.cwd()],
): string {
  const isForbidden = (candidate: string): boolean => forbiddenRoots.some(root => isPathInsideRoot(candidate, root, platform));

  const candidates: string[] = [];
  if (platform === 'win32') {
    const envBase = env.LOCALAPPDATA?.trim();
    if (envBase && isAbsoluteForPlatform(envBase, platform)) {
      candidates.push(pathWin32.resolve(pathWin32.join(envBase, 'PhotonPilot', 'llm-config.json')));
    }
    candidates.push(pathWin32.resolve(pathWin32.join(homedir(), 'AppData', 'Local', 'PhotonPilot', 'llm-config.json')));
    candidates.push(pathWin32.resolve(pathWin32.join(tmpdir(), 'PhotonPilot', 'llm-config.json')));
  } else {
    // Per XDG Base Directory Specification, relative XDG_CONFIG_HOME values MUST be ignored.
    const envXdg = env.XDG_CONFIG_HOME?.trim();
    if (envXdg && isAbsoluteForPlatform(envXdg, platform)) {
      candidates.push(pathPosix.resolve(pathPosix.join(envXdg, 'photonpilot', 'llm-config.json')));
    }
    const posixHome = homedir().replace(/\\/g, '/');
    const posixTmp = tmpdir().replace(/\\/g, '/');
    candidates.push(pathPosix.resolve(pathPosix.join(posixHome, '.config', 'photonpilot', 'llm-config.json')));
    candidates.push(pathPosix.resolve(pathPosix.join(posixTmp, 'photonpilot-config', 'llm-config.json')));
  }

  for (const candidate of candidates) {
    if (!isForbidden(candidate)) return candidate;
  }
  throw new HarnessError('INVALID_LLM_CONFIG', 'Could not resolve a default LLM config path outside workspace roots', 500);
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
  if (a === 0) return 'blocked';
  if (a === 127) return 'loopback';
  if (a === 169 && b === 254) return 'blocked';
  if (a === 100 && b === 100 && c === 100 && d === 200) return 'blocked';
  if (a >= 224) return 'blocked';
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
    if (groups.every(g => g === 0)) return 'blocked';
    if (g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0 && g6 === 0 && g7 === 1) return 'loopback';
    const isMapped = g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0xffff;
    const isCompat = g0 === 0 && g1 === 0 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0;
    const isNat64 = g0 === 0x0064 && g1 === 0xff9b && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0;
    if (isMapped || isCompat || isNat64) {
      return classifyIPv4([(g6 >> 8) & 0xff, g6 & 0xff, (g7 >> 8) & 0xff, g7 & 0xff]);
    }
    if (g0 === 0xfd00 && g1 === 0x0ec2 && g2 === 0 && g3 === 0 && g4 === 0 && g5 === 0 && g6 === 0 && g7 === 0x0254) {
      return 'blocked';
    }
    if ((g0 & 0xffc0) === 0xfe80) return 'blocked';
    if ((g0 & 0xff00) === 0xff00) return 'blocked';
    if ((g0 & 0xfe00) === 0xfc00) return 'private';
    return 'public';
  }
  return 'blocked';
}

function normalizeHostForCheck(rawHostname: string): string {
  return rawHostname.trim().replace(/^\[|\]$/g, '').replace(/\.$/, '').toLowerCase();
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

async function resolveAndValidateHostAddresses(
  hostname: string,
  allowPrivate: boolean,
  resolveAddresses: (hostname: string) => Promise<Array<{ address: string; family?: number }>>,
): Promise<Array<{ address: string; family: 4 | 6 }>> {
  const host = normalizeHostForCheck(hostname);
  if (isIP(host)) {
    const cls = classifyIPAddress(host);
    if (cls === 'blocked') {
      throw new HarnessError('BLOCKED_LLM_TARGET', 'Link-local, metadata, unspecified, or reserved IP targets are blocked', 400);
    }
    if (cls === 'private' && !allowPrivate) {
      throw new HarnessError('BLOCKED_LLM_TARGET', 'Private network LLM hosts are blocked unless PI_ALLOW_PRIVATE_LLM_HOSTS=1 is set', 400);
    }
    return [{ address: host, family: isIP(host) === 6 ? 6 : 4 }];
  }

  const rawEntries = await resolveAddresses(host);
  if (!rawEntries.length) {
    throw new HarnessError('BLOCKED_LLM_TARGET', 'Could not resolve LLM endpoint host', 502);
  }
  const validated: Array<{ address: string; family: 4 | 6 }> = [];
  for (const entry of rawEntries) {
    const cls = classifyIPAddress(entry.address);
    if (host === 'localhost') {
      if (cls !== 'loopback') {
        throw new HarnessError('BLOCKED_LLM_TARGET', 'localhost resolved to a non-loopback address', 400);
      }
    } else {
      // Non-localhost domains resolving to loopback or blocked ranges are DNS rebinding targets.
      if (cls === 'blocked' || cls === 'loopback') {
        throw new HarnessError('BLOCKED_LLM_TARGET', 'LLM endpoint resolved to a blocked, loopback, or metadata IP address', 400);
      }
      if (cls === 'private' && !allowPrivate) {
        throw new HarnessError('BLOCKED_LLM_TARGET', 'LLM endpoint resolved to a private network IP (set PI_ALLOW_PRIVATE_LLM_HOSTS=1 to allow)', 400);
      }
    }
    const family: 4 | 6 = entry.family === 6 || isIP(entry.address) === 6 ? 6 : 4;
    validated.push({ address: entry.address, family });
  }
  return validated;
}

type NodeLookupCallback = (
  err: NodeJS.ErrnoException | null,
  address?: string | Array<{ address: string; family: number }>,
  family?: number,
) => void;

function createPinnedLookup(
  allowPrivate: boolean,
  resolveAddresses: (hostname: string) => Promise<Array<{ address: string; family?: number }>>,
) {
  return function pinnedLookup(hostname: string, options: any, callback: NodeLookupCallback): void {
    const cb = typeof options === 'function' ? options : callback;
    const wantAll = typeof options === 'object' && options !== null && Boolean(options.all);
    void resolveAndValidateHostAddresses(hostname, allowPrivate, resolveAddresses).then(
      validated => {
        if (wantAll) cb(null, validated);
        else cb(null, validated[0]!.address, validated[0]!.family);
      },
      err => cb(err as NodeJS.ErrnoException),
    );
  };
}

async function nodeHttpFetchWithPinnedLookup(
  parsed: URL,
  input: Parameters<typeof fetch>[0],
  init: RequestInit | undefined,
  pinnedLookup: ReturnType<typeof createPinnedLookup>,
): Promise<Response> {
  const reqObj = input instanceof Request ? input : undefined;
  const method = (init?.method ?? reqObj?.method ?? 'GET').toUpperCase();
  const headers = new Headers(reqObj?.headers);
  if (init?.headers) {
    new Headers(init.headers).forEach((value, key) => headers.set(key, value));
  }
  const rawHeaders: Record<string, string> = {};
  headers.forEach((value, key) => { rawHeaders[key] = value; });
  if (!headers.has('host')) rawHeaders.host = parsed.host;

  let bodyBuf: Buffer | undefined;
  if (init?.body !== undefined && init?.body !== null) {
    bodyBuf = Buffer.from(await new Response(init.body).arrayBuffer());
  } else if (reqObj && method !== 'GET' && method !== 'HEAD') {
    bodyBuf = Buffer.from(await reqObj.arrayBuffer());
  }

  const transport = parsed.protocol === 'https:' ? https : http;
  const signal = init?.signal ?? reqObj?.signal;

  return new Promise<Response>((resolveResponse, rejectResponse) => {
    const req = transport.request(
      {
        protocol: parsed.protocol,
        hostname: parsed.hostname,
        port: parsed.port || undefined,
        path: `${parsed.pathname}${parsed.search}`,
        method,
        headers: rawHeaders,
        lookup: pinnedLookup as any,
        ...(parsed.protocol === 'https:' ? { servername: parsed.hostname } : {}),
        ...(signal ? { signal } : {}),
      },
      res => {
        const status = res.statusCode ?? 500;
        if (status >= 300 && status < 400) {
          res.resume();
          rejectResponse(new HarnessError('REDIRECT_BLOCKED', `HTTP redirect (${status}) is blocked for LLM endpoints`, 502));
          return;
        }
        const respHeaders = new Headers();
        for (const [k, v] of Object.entries(res.headers)) {
          if (Array.isArray(v)) {
            for (const item of v) respHeaders.append(k, item);
          } else if (v !== undefined) {
            respHeaders.set(k, v);
          }
        }
        const webBody = status === 204 || status === 304 ? null : (Readable.toWeb(res) as ReadableStream);
        resolveResponse(new Response(webBody, { status, statusText: res.statusMessage ?? '', headers: respHeaders }));
      },
    );
    req.once('error', err => {
      if (err instanceof HarnessError) rejectResponse(err);
      else rejectResponse(err);
    });
    if (bodyBuf && bodyBuf.length > 0) req.end(bodyBuf);
    else req.end();
  });
}

export function createSafeLLMFetch(env: Env = process.env, deps: SafeFetchDeps = {}): SafeLLMFetch {
  const allowPrivate = isPrivateLLMHostsAllowed(env);
  const resolveAddresses = deps.lookup ?? (async (hostname: string) => dnsLookup(hostname, { all: true }));
  const pinnedLookup = createPinnedLookup(allowPrivate, resolveAddresses);

  let undiciModulePromise: Promise<any | null> | undefined;
  let undiciAgent: { close: () => Promise<void> } | undefined;

  async function getUndiciTransport(): Promise<{ fetch: typeof fetch; agent: any } | null> {
    if (!undiciModulePromise) {
      undiciModulePromise = import('undici').catch(() => null);
    }
    const mod = await undiciModulePromise;
    if (!mod || typeof mod.Agent !== 'function' || typeof mod.fetch !== 'function') return null;
    if (!undiciAgent) {
      undiciAgent = new mod.Agent({
        connect: {
          lookup: pinnedLookup,
        },
        keepAliveTimeout: 1000,
      });
    }
    return { fetch: mod.fetch as typeof fetch, agent: undiciAgent };
  }

  const safeLLMFetch = (async function safeLLMFetch(
    input: Parameters<typeof fetch>[0],
    init?: Parameters<typeof fetch>[1],
  ): Promise<Response> {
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

    if (deps.baseFetch) {
      const host = normalizeHostForCheck(parsed.hostname);
      if (!isIP(host)) {
        await resolveAndValidateHostAddresses(host, allowPrivate, resolveAddresses);
      }
      const response = await deps.baseFetch(input, { ...init, redirect: 'manual' });
      if (response.status >= 300 && response.status < 400) {
        void response.body?.cancel().catch(() => undefined);
        throw new HarnessError('REDIRECT_BLOCKED', `HTTP redirect (${response.status}) is blocked for LLM endpoints`, 502);
      }
      return response;
    }

    const undiciTransport = await getUndiciTransport();
    if (undiciTransport) {
      try {
        const nextInit = { ...init, redirect: 'manual' as const, dispatcher: undiciTransport.agent };
        const response = await undiciTransport.fetch(input, nextInit as any);
        if (response.status >= 300 && response.status < 400) {
          void response.body?.cancel().catch(() => undefined);
          throw new HarnessError('REDIRECT_BLOCKED', `HTTP redirect (${response.status}) is blocked for LLM endpoints`, 502);
        }
        return response;
      } catch (err) {
        if (err instanceof HarnessError) throw err;
        if (err instanceof Error && err.cause instanceof HarnessError) throw err.cause;
        throw err;
      }
    }

    return nodeHttpFetchWithPinnedLookup(parsed, input, init, pinnedLookup);
  }) as SafeLLMFetch;

  safeLLMFetch.close = async () => {
    if (undiciAgent) {
      const target = undiciAgent;
      undiciAgent = undefined;
      await target.close().catch(() => undefined);
    }
  };

  return safeLLMFetch;
}

export function validateBaseUrl(raw: unknown, options: { allowPrivate?: boolean } = {}): string {
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must be a string', 400);
  if (CONTROL_CHARS_RE.test(raw)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'base_url must not contain control characters', 400);
  }
  const trimmed = raw.trim();
  if (
    !trimmed ||
    !withinUnicodeAndByteLimit(trimmed, MAX_BASE_URL_CHARS, MAX_BASE_URL_BYTES) ||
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
  if (CONTROL_CHARS_RE.test(raw)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'model must be 1–256 characters (max 1024 UTF-8 bytes) without control characters', 400);
  }
  const trimmed = raw.trim();
  if (!trimmed || !withinUnicodeAndByteLimit(trimmed, MAX_MODEL_CHARS, MAX_MODEL_BYTES)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'model must be 1–256 characters (max 1024 UTF-8 bytes) without control characters', 400);
  }
  return trimmed;
}

export function validateApiKey(raw: unknown): string {
  if (raw === undefined || raw === '') return '';
  if (typeof raw !== 'string') throw new HarnessError('INVALID_LLM_CONFIG', 'api_key must be a string', 400);
  if (CONTROL_CHARS_RE.test(raw)) {
    throw new HarnessError('INVALID_LLM_CONFIG', 'api_key contains invalid characters or exceeds length limit', 400);
  }
  const trimmed = raw.trim();
  if (!trimmed) return '';
  if (Array.from(trimmed).length < MIN_API_KEY_CHARS || !withinUnicodeAndByteLimit(trimmed, MAX_API_KEY_CHARS, MAX_API_KEY_BYTES)) {
    throw new HarnessError(
      'INVALID_LLM_CONFIG',
      `api_key must be ${MIN_API_KEY_CHARS}–${MAX_API_KEY_CHARS} characters (max ${MAX_API_KEY_BYTES} UTF-8 bytes) without control characters`,
      400,
    );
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
  const clear_api_key = raw.clear_api_key === true;
  if (clear_api_key && typeof raw.api_key === 'string' && raw.api_key.trim() !== '') {
    throw new HarnessError('INVALID_LLM_CONFIG', 'Cannot provide api_key and clear_api_key simultaneously', 400);
  }
  const base_url = validateBaseUrl(raw.base_url, options);
  const protocol = validateProtocol(raw.protocol);
  const model = validateModel(raw.model);
  const api_key = validateApiKey(raw.api_key);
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
    const b64 = Buffer.from(secret, 'utf8').toString('base64');
    if (b64) text = text.split(b64).join('[REDACTED]');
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

export function classifyProbeError(error: unknown): string {
  const errObj = error instanceof Error ? error : undefined;
  const harnessErr = error instanceof HarnessError
    ? error
    : (errObj && errObj.cause instanceof HarnessError ? errObj.cause : undefined);
  if (harnessErr) {
    if (harnessErr.code === 'REDIRECT_BLOCKED') {
      return '上游端点触发了 HTTP 重定向，出于安全策略已拦截（REDIRECT_BLOCKED）。';
    }
    if (harnessErr.code === 'BLOCKED_LLM_TARGET') {
      return '目标请求地址违反出站安全策略已被拦截（BLOCKED_LLM_TARGET）。';
    }
  }
  if (errObj && (errObj.name === 'AbortError' || errObj.name === 'TimeoutError')) {
    return '探测请求超时或已取消（PROBE_TIMEOUT），请检查网络连通性与端点地址。';
  }
  const statusVal = typeof (error as any)?.status === 'number'
    ? (error as any).status
    : typeof (error as any)?.statusCode === 'number'
      ? (error as any).statusCode
      : undefined;
  const rawMessage = errObj ? errObj.message : typeof error === 'string' ? error : '';
  const statusMatch = statusVal ?? (() => {
    const m = rawMessage.match(/\b(400|401|403|404|408|422|429|5\d\d)\b/);
    return m ? Number(m[1]) : undefined;
  })();

  if (statusMatch === 401) return '上游鉴权失败（HTTP 401），请检查 API Key 是否有效。';
  if (statusMatch === 403) return '上游权限不足（HTTP 403），请检查密钥权限或账号状态。';
  if (statusMatch === 404) return '上游接口或模型不存在（HTTP 404），请检查请求地址、协议类型与模型名称。';
  if (statusMatch === 408) return '上游请求超时（HTTP 408），请检查网络连通性后重试。';
  if (statusMatch === 429) return '上游触发限流或配额不足（HTTP 429），请稍后重试。';
  if (statusMatch === 400 || statusMatch === 422) return '上游拒绝了探测请求（HTTP 400），请检查协议类型与模型名称。';
  if (statusMatch !== undefined && statusMatch >= 500 && statusMatch < 600) {
    return '上游服务端异常（HTTP 5xx），请稍后重试或检查中转服务状态。';
  }
  if (/abort|timeout|timed out/i.test(rawMessage)) {
    return '探测请求超时或已取消（PROBE_TIMEOUT），请检查网络连通性与端点地址。';
  }
  if (/redirect/i.test(rawMessage)) {
    return '上游端点触发了 HTTP 重定向，出于安全策略已拦截（REDIRECT_BLOCKED）。';
  }
  if (/ENOTFOUND|ECONNREFUSED|ECONNRESET|ETIMEDOUT|EAI_AGAIN|certificate|TLS|SSL|fetch failed|socket/i.test(rawMessage)) {
    return '无法连接到上游模型服务（NETWORK_ERROR），请检查请求地址、端口与 TLS 配置。';
  }
  return '模型连通性探测失败（PROBE_FAILED），请检查请求地址、协议类型、模型名称与凭据。';
}

export function containsSecret(payload: unknown, secrets: readonly (string | undefined)[]): boolean {
  const exactNeedles = new Set<string>();
  const lowerNeedles = new Set<string>();
  for (const rawSecret of secrets) {
    const secret = rawSecret?.trim();
    if (!secret) continue;
    exactNeedles.add(secret);
    lowerNeedles.add(secret.toLowerCase());

    const encoded = encodeURIComponent(secret);
    if (encoded) {
      exactNeedles.add(encoded);
      lowerNeedles.add(encoded.toLowerCase());
    }

    const b64 = Buffer.from(secret, 'utf8').toString('base64');
    if (b64) {
      exactNeedles.add(b64);
      const unpadded = b64.replace(/=+$/, '');
      if (unpadded.length >= 4) exactNeedles.add(unpadded);
      const b64url = unpadded.replace(/\+/g, '-').replace(/\//g, '_');
      if (b64url.length >= 4) exactNeedles.add(b64url);
    }
  }
  if (exactNeedles.size === 0 && lowerNeedles.size === 0) return false;

  const exactList = [...exactNeedles];
  const lowerList = [...lowerNeedles];
  const hasNeedle = (text: string): boolean => {
    for (const needle of exactList) {
      if (text.includes(needle)) return true;
    }
    const lowered = text.toLowerCase();
    for (const needle of lowerList) {
      if (lowered.includes(needle)) return true;
    }
    return false;
  };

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

export function readPersistedLLMConfig(
  filePath: string,
  options: { allowPrivate?: boolean; platform?: NodeJS.Platform } = {},
): PersistedLLMConfig | undefined {
  const platform = options.platform ?? process.platform;
  let fileStat: ReturnType<typeof lstatSync>;
  try {
    fileStat = lstatSync(filePath);
  } catch (err: any) {
    if (err?.code === 'ENOENT') return undefined;
    throw new HarnessError('INSECURE_CONFIG_FILE', 'Could not inspect LLM config file safely', 500);
  }

  if (fileStat.isSymbolicLink() || !fileStat.isFile()) {
    throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config file must be a regular file and must not be a symlink', 500);
  }

  if (platform !== 'win32') {
    const dirStat = lstatSync(dirname(filePath));
    if (dirStat.isSymbolicLink() || !dirStat.isDirectory()) {
      throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config parent directory must not be a symlink', 500);
    }
    const uid = typeof process.getuid === 'function' ? process.getuid() : undefined;
    if (uid !== undefined && (dirStat.uid !== uid || fileStat.uid !== uid)) {
      throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config file or directory is not owned by the current user', 500);
    }
    if ((dirStat.mode & 0o1077) !== 0) {
      throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config parent directory permissions must not be group/world/sticky accessible', 500);
    }
    if ((fileStat.mode & 0o077) !== 0) {
      throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config file permissions must be 0600 or stricter', 500);
    }
  }

  const openFlags = fsConstants.O_RDONLY | (platform !== 'win32' ? (fsConstants.O_NOFOLLOW ?? 0) : 0);
  let fd: number | undefined;
  let rawText: string;
  try {
    fd = openSync(filePath, openFlags);
    const openedStat = fstatSync(fd);
    if (!openedStat.isFile()) {
      throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config target is not a regular file', 500);
    }
    if (platform !== 'win32') {
      const uid = typeof process.getuid === 'function' ? process.getuid() : undefined;
      if (uid !== undefined && openedStat.uid !== uid) {
        throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config file owner mismatch', 500);
      }
      if ((openedStat.mode & 0o077) !== 0) {
        throw new HarnessError('INSECURE_CONFIG_FILE', 'LLM config file permissions are too broad', 500);
      }
    }
    rawText = readFileSync(fd, 'utf8');
  } catch (err) {
    if (err instanceof HarnessError) throw err;
    throw new HarnessError('INSECURE_CONFIG_FILE', 'Could not read LLM config file safely', 500);
  } finally {
    if (fd !== undefined) closeSync(fd);
  }

  try {
    const parsed = JSON.parse(rawText) as Record<string, unknown>;
    if (!isPlainRecord(parsed)) return undefined;
    const base_url = validateBaseUrl(parsed.base_url, { allowPrivate: options.allowPrivate ?? false });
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
  exec(command: string, args: string[], envOverrides?: NodeJS.ProcessEnv): WindowsAclExecResult {
    const res = spawnSync(command, args, {
      encoding: 'utf8',
      shell: false,
      timeout: 10_000,
      ...(envOverrides ? { env: { ...process.env, ...envOverrides } } : {}),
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

interface StructuredWindowsAclRule {
  sid: string;
  type: string;
  inherited: boolean;
  rights: number;
}

interface StructuredWindowsAcl {
  protected: boolean;
  rules: StructuredWindowsAclRule[];
}

function verifyStructuredWindowsAclJson(sid: string, stdout: string): void {
  let parsed: any;
  try {
    parsed = JSON.parse(stdout.trim());
  } catch {
    throw new Error('Failed to parse structured Windows ACL JSON output');
  }
  if (!isPlainRecord(parsed) || parsed.protected !== true) {
    throw new Error('Windows ACL inheritance protection is not enabled on secret file');
  }
  const rawRules = Array.isArray(parsed.rules) ? parsed.rules : parsed.rules ? [parsed.rules] : [];
  const rules = rawRules as StructuredWindowsAcl['rules'];
  if (rules.length !== 1) {
    throw new Error(`Expected exactly 1 owner ACE on secret file, found ${rules.length}`);
  }
  const ace = rules[0]!;
  if (typeof ace.sid !== 'string' || ace.sid.toLowerCase() !== sid.toLowerCase()) {
    throw new Error('Secret file ACL SID does not match current user');
  }
  if (ace.type !== 'Allow') {
    throw new Error('Secret file ACL rule is not Allow');
  }
  if (ace.inherited !== false) {
    throw new Error('Secret file still contains inherited Windows ACL entries');
  }
  if (typeof ace.rights !== 'number' || (ace.rights & WINDOWS_FULL_CONTROL_MASK) !== WINDOWS_FULL_CONTROL_MASK) {
    throw new Error('Secret file ACL does not grant expected owner FullControl permission');
  }
}

function tightenWindowsPermissionsOrThrow(filePath: string, runner: WindowsAclRunner): void {
  const whoami = runner.exec('whoami', ['/user', '/fo', 'csv', '/nh']);
  if (whoami.error || whoami.status !== 0) {
    throw new Error('Failed to resolve current Windows user SID via whoami');
  }
  const { sid } = parseWhoamiCsv(whoami.stdout);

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

  // Pass filePath via Unicode environment variable to avoid shell quoting and console codepage corruption on CJK/space paths.
  const verify = runner.exec(
    'powershell.exe',
    ['-NoProfile', '-NonInteractive', '-Command', WINDOWS_GET_ACL_SCRIPT],
    { PP_ACL_TARGET: filePath },
  );
  if (verify.error || verify.status !== 0) {
    throw new Error('Failed to verify Windows ACL via structured SID query');
  }
  verifyStructuredWindowsAclJson(sid, verify.stdout);
}

export interface ParentDirFsOps {
  lstat?: typeof lstat;
  mkdir?: typeof mkdir;
  getuid?: () => number;
}

export async function ensureSafeParentDirectory(
  dirPath: string,
  effectivePlatform: NodeJS.Platform,
  fsOps: ParentDirFsOps = {},
): Promise<void> {
  const lstatFn = fsOps.lstat ?? lstat;
  const mkdirFn = fsOps.mkdir ?? mkdir;
  if (effectivePlatform === 'win32') {
    try {
      const existing = await lstatFn(dirPath);
      if (existing.isSymbolicLink() || !existing.isDirectory()) {
        throw new HarnessError('INSECURE_CONFIG_DIRECTORY', 'Secret config parent directory must not be a symlink', 500);
      }
    } catch (err: any) {
      if (err instanceof HarnessError) throw err;
      if (err?.code !== 'ENOENT') throw err;
      await mkdirFn(dirPath, { recursive: true, mode: 0o700 });
    }
    return;
  }

  const uid = fsOps.getuid ? fsOps.getuid() : (typeof process.getuid === 'function' ? process.getuid() : undefined);
  let existing: Awaited<ReturnType<typeof lstat>> | undefined;
  try {
    existing = await lstatFn(dirPath);
  } catch (err: any) {
    if (err?.code !== 'ENOENT') throw err;
  }

  if (existing) {
    if (existing.isSymbolicLink() || !existing.isDirectory()) {
      throw new HarnessError('INSECURE_CONFIG_DIRECTORY', 'Secret config parent directory must not be a symlink', 500);
    }
    if (uid !== undefined && Number(existing.uid) !== uid) {
      throw new HarnessError('INSECURE_CONFIG_DIRECTORY', 'Secret config parent directory is not owned by current user', 500);
    }
    // Never mutate permissions on an existing shared/sticky/broad directory (e.g. /tmp or 0775).
    const mode = Number(existing.mode);
    if ((mode & 0o1000) !== 0 || (mode & 0o077) !== 0) {
      throw new HarnessError(
        'INSECURE_CONFIG_DIRECTORY',
        'Existing secret config parent directory has broad or sticky permissions; use a dedicated 0700 directory',
        500,
      );
    }
    return;
  }

  // Create exclusively via mode 0o700 without path-based chmod; re-verify with lstat to reject concurrent races.
  await mkdirFn(dirPath, { recursive: true, mode: 0o700 });
  const created = await lstatFn(dirPath);
  const createdMode = Number(created.mode);
  if (
    created.isSymbolicLink() ||
    !created.isDirectory() ||
    (uid !== undefined && Number(created.uid) !== uid) ||
    (createdMode & 0o1077) !== 0
  ) {
    throw new HarnessError('INSECURE_CONFIG_DIRECTORY', 'Created secret config directory failed security verification', 500);
  }
}

async function assertSafeTargetForOverwrite(filePath: string, effectivePlatform: NodeJS.Platform): Promise<void> {
  try {
    const existing = await lstat(filePath);
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error('Secret config target must not be a symlink');
    }
    if (effectivePlatform !== 'win32') {
      const uid = typeof process.getuid === 'function' ? process.getuid() : undefined;
      if (uid !== undefined && existing.uid !== uid) {
        throw new Error('Secret config target is not owned by current user');
      }
    }
  } catch (err: any) {
    if (err?.code === 'ENOENT' || err?.code === 'ENOTDIR') return;
    throw err;
  }
}

export async function atomicWriteSecretFile(
  filePath: string,
  data: PersistedLLMConfig,
  aclRunner?: WindowsAclRunner,
  forbiddenRoots: readonly string[] = [REPO_ROOT, WEB_ROOT],
): Promise<void> {
  const runner = aclRunner ?? defaultWindowsAclRunner;
  const effectivePlatform = runner.platform ?? process.platform;
  const dir = dirname(filePath);

  // 1. Reject targets or parent directories resolving inside repository / Vite serving roots before touching disk.
  if (
    forbiddenRoots.some(root =>
      isPathInsideRoot(filePath, root, effectivePlatform) || isPathInsideRoot(dir, root, effectivePlatform),
    )
  ) {
    throw new HarnessError(
      'INSECURE_CONFIG_DIRECTORY',
      'Secret config path must reside outside the repository and Vite workspace root',
      500,
    );
  }

  // 2. Validate existing target safety before checking or creating the parent directory.
  await assertSafeTargetForOverwrite(filePath, effectivePlatform);

  // 3. Validate existing parent directory (without mutating shared/sticky dirs) or create dedicated 0700 dir.
  await ensureSafeParentDirectory(dir, effectivePlatform);

  // 4. Re-verify resolved parent directory remains outside forbidden roots after creation/inspection.
  if (forbiddenRoots.some(root => isPathInsideRoot(dir, root, effectivePlatform))) {
    throw new HarnessError(
      'INSECURE_CONFIG_DIRECTORY',
      'Secret config parent directory resolved inside the repository or Vite workspace root',
      500,
    );
  }

  const tmpPath = `${filePath}.${randomBytes(8).toString('hex')}.tmp`;
  const payload = JSON.stringify(data, null, 2) + '\n';

  let handle: Awaited<ReturnType<typeof open>> | undefined;
  try {
    if (effectivePlatform === 'win32') {
      // 1. Create an EMPTY temp file first so zero plaintext exists on disk before ACL is locked down.
      handle = await open(tmpPath, fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL, 0o600);
      await handle.close();
      handle = undefined;

      // 2. Lock down and structurally verify owner-only SID ACL BEFORE writing plaintext.
      tightenWindowsPermissionsOrThrow(tmpPath, runner);

      // 3. Re-open the already-restricted temp file in-place, write plaintext, fsync, and close.
      handle = await open(tmpPath, fsConstants.O_RDWR);
      await handle.writeFile(payload, 'utf8');
      await handle.sync();
      await handle.close();
      handle = undefined;
    } else {
      // POSIX: create exclusively with O_NOFOLLOW, keep the exact fd for fchmod(0o600), write, fsync, and close.
      const flags = fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | (fsConstants.O_NOFOLLOW ?? 0);
      handle = await open(tmpPath, flags, 0o600);
      await handle.chmod(0o600);
      const st = await handle.stat();
      if (!st.isFile() || (Number(st.mode) & 0o077) !== 0) {
        throw new Error('Temporary secret file permissions could not be locked to 0600');
      }
      await handle.writeFile(payload, 'utf8');
      await handle.sync();
      await handle.close();
      handle = undefined;
    }

    // Re-check target immediately before atomic replace to narrow symlink swap races.
    await assertSafeTargetForOverwrite(filePath, effectivePlatform);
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
  private insecureConfigError: HarnessError | undefined;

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
      this.loadFromDisk();
    }
  }

  private loadFromDisk(): void {
    if (!this.configPath) return;
    try {
      this.saved = readPersistedLLMConfig(this.configPath, { allowPrivate: this.allowPrivate() });
      this.insecureConfigError = undefined;
    } catch (err) {
      this.saved = undefined;
      this.insecureConfigError = err instanceof HarnessError
        ? err
        : new HarnessError('INSECURE_CONFIG_FILE', 'LLM config file failed security checks', 500);
    }
  }

  getSecurityError(): HarnessError | undefined {
    return this.insecureConfigError;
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
    if (this.insecureConfigError) return { mode: 'none' };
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
    if (this.insecureConfigError) throw this.insecureConfigError;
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
      } catch (error) {
        if (error instanceof HarnessError) throw error;
        throw new HarnessError('CONFIG_PERSIST_FAILED', 'Could not persist LLM configuration securely', 500);
      }
    }
    this.saved = record;
    this.insecureConfigError = undefined;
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

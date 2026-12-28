import { createServer } from 'node:http';
import type { IncomingMessage, Server, ServerResponse } from 'node:http';
import { createHash, timingSafeEqual } from 'node:crypto';
import { isIP } from 'node:net';
import { HarnessError } from './types.js';
import { parseRequest } from './schema.js';
import { PlannerService } from './service.js';
import { classifyIPAddress } from './llm-config.js';

const MAX_BODY = 256 * 1024;

export function constantTimeToken(received: string, expected: string): boolean {
  return timingSafeEqual(createHash('sha256').update(received).digest(), createHash('sha256').update(expected).digest());
}

export function isLoopbackHostHeader(authority: string | undefined): boolean {
  if (!authority) return false;
  const trimmed = authority.trim();
  if (!trimmed || /[\s/@\\]/.test(trimmed)) return false;
  let host = trimmed;
  if (host.startsWith('[')) {
    const end = host.indexOf(']');
    if (end <= 1) return false;
    const rest = host.slice(end + 1);
    if (rest && !/^:\d{1,5}$/.test(rest)) return false;
    host = host.slice(1, end);
  } else {
    const colon = host.indexOf(':');
    if (colon >= 0) {
      if (host.indexOf(':', colon + 1) >= 0) return false;
      if (!/^\d{1,5}$/.test(host.slice(colon + 1))) return false;
      host = host.slice(0, colon);
    }
  }
  host = host.replace(/\.$/, '').toLowerCase();
  if (host === 'localhost') return true;
  return isIP(host) !== 0 && classifyIPAddress(host) === 'loopback';
}

export function isLoopbackRemoteAddress(remoteAddress: string | undefined): boolean {
  if (!remoteAddress) return false;
  const trimmed = remoteAddress.trim();
  if (!trimmed) return false;
  return isIP(trimmed) !== 0 && classifyIPAddress(trimmed) === 'loopback';
}

export function createHarnessServer(service = new PlannerService(), token = process.env.HARNESS_TOKEN ?? ''): Server {
  const server = createServer((req, res) => { void handle(req, res).catch(() => { if (!res.headersSent) reply(res, 500, { error: 'Internal harness error', code: 'INTERNAL' }); else res.end(); }); });
  server.requestTimeout = 15_000;
  server.headersTimeout = 10_000;
  server.keepAliveTimeout = 5_000;
  async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const path = new URL(req.url ?? '/', 'http://localhost').pathname;
    try {
      // Align token-free local mode with Go control plane: block DNS-rebound Host headers
      // and non-loopback callers (including no-Origin GET requests).
      if (!token) {
        if (!isLoopbackHostHeader(req.headers.host)) {
          throw new HarnessError('HOST_DENIED', 'Token-free local mode requires a localhost or loopback Host', 403);
        }
        if (!isLoopbackRemoteAddress(req.socket?.remoteAddress)) {
          throw new HarnessError('FORBIDDEN_REMOTE', 'Token-free local mode accepts loopback callers only', 403);
        }
      }
      if (req.method === 'GET' && path === '/health') { reply(res, 200, { status: 'ok', version: '0.3.2', service: 'agent-harness' }); return; }
      // This is an internal service. Browser callers must use the Go control plane.
      if (req.headers.origin) throw new HarnessError('FORBIDDEN_ORIGIN', 'Call the harness through the control plane', 403);
      if (token && !constantTimeToken(req.headers.authorization ?? '', `Bearer ${token}`)) throw new HarnessError('UNAUTHORIZED', 'Valid harness service token required', 401);
      if (req.method === 'GET' && path === '/v1/runtimes') { reply(res, 200, await service.runtimes()); return; }
      if (req.method === 'GET' && path === '/v1/status') {
        reply(res, 200, { status: 'ok', runtimes: await service.runtimes(), llm_config: service.getLLMConfig() });
        return;
      }
      if (req.method === 'GET' && path === '/v1/llm-config') { reply(res, 200, service.getLLMConfig()); return; }
      if (req.method === 'PUT' && path === '/v1/llm-config') {
        if (!(req.headers['content-type'] ?? '').toLowerCase().startsWith('application/json')) throw new HarnessError('CONTENT_TYPE', 'Content-Type application/json required', 415);
        reply(res, 200, await service.updateLLMConfig(await readJSON(req)));
        return;
      }
      if (req.method === 'POST' && path === '/v1/llm-config/test') {
        if (!(req.headers['content-type'] ?? '').toLowerCase().startsWith('application/json')) throw new HarnessError('CONTENT_TYPE', 'Content-Type application/json required', 415);
        const body = await readJSON(req);
        const controller = new AbortController();
        const disconnected = () => { if (!res.writableEnded) controller.abort(); };
        res.on('close', disconnected);
        try { reply(res, 200, await service.testLLMConfig(body, controller.signal)); }
        finally { res.off('close', disconnected); }
        return;
      }
      if (req.method === 'POST' && path === '/v1/plan') {
        if (!(req.headers['content-type'] ?? '').toLowerCase().startsWith('application/json')) throw new HarnessError('CONTENT_TYPE', 'Content-Type application/json required', 415);
        const request = parseRequest(await readJSON(req));
        const controller = new AbortController();
        const disconnected = () => { if (!res.writableEnded) controller.abort(); };
        res.on('close', disconnected);
        try { reply(res, 200, await service.plan(request, controller.signal)); }
        finally { res.off('close', disconnected); }
        return;
      }
      throw new HarnessError('NOT_FOUND', 'Route not found', 404);
    } catch (error) {
      const failure = error instanceof HarnessError ? error : new HarnessError('INTERNAL', 'Internal harness error', 500);
      if (!res.headersSent && !res.destroyed) reply(res, failure.status, { error: failure.message, code: failure.code });
    }
  }
  return server;
}

function reply(res: ServerResponse, status: number, data: unknown) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' });
  res.end(JSON.stringify(data));
}

function readJSON(req: IncomingMessage): Promise<unknown> {
  const declared = Number(req.headers['content-length'] ?? 0);
  if (!Number.isFinite(declared) || declared > MAX_BODY) { req.resume(); return Promise.reject(new HarnessError('BODY_TOO_LARGE', 'Plan request exceeds 256 KiB', 413)); }
  return new Promise((resolve, reject) => {
    let bytes = 0;
    const chunks: Buffer[] = [];
    let settled = false;
    req.on('data', (chunk: Buffer) => {
      if (settled) return;
      bytes += chunk.length;
      if (bytes > MAX_BODY) { settled = true; chunks.length = 0; reject(new HarnessError('BODY_TOO_LARGE', 'Plan request exceeds 256 KiB', 413)); return; }
      chunks.push(chunk);
    });
    req.once('end', () => {
      if (settled) return;
      settled = true;
      try { resolve(JSON.parse(Buffer.concat(chunks).toString('utf8'))); }
      catch { reject(new HarnessError('INVALID_JSON', 'Request body must be valid JSON', 400)); }
    });
    req.once('error', () => { if (!settled) { settled = true; reject(new HarnessError('REQUEST_ABORTED', 'Request stream was interrupted', 400)); } });
    req.once('aborted', () => { if (!settled) { settled = true; reject(new HarnessError('REQUEST_ABORTED', 'Request stream was interrupted', 400)); } });
  });
}

export function knowledge(): { limits: Record<string, number>; [key: string]: unknown };
export function preflight(spec: unknown): {code: 'SCHEMA_ERROR' | 'GUARDRAIL_REJECTED'; message: string} | null;
export function resolveBackend(spec: object): {backend_id: string; fidelity_tier: string; code?: never} |
  {code: 'SCHEMA_ERROR' | 'GUARDRAIL_REJECTED'; message: string; backend_id?: never};

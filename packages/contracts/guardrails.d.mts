export function knowledge(): { limits: Record<string, number>; [key: string]: unknown };
export function preflight(spec: unknown): {code: 'SCHEMA_ERROR' | 'GUARDRAIL_REJECTED'; message: string} | null;

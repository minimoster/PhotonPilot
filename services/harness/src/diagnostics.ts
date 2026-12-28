import { HarnessError } from './types.js';

const directions = {
  SCHEMA_ERROR: ['correct_schema', 'Check field types and required fields'],
  GUARDRAIL_REJECTED: ['reject_and_replan', 'Review conflicting physical constraints and replan'],
  PHYSICS_ANOMALY: ['review_physics', 'Inspect convergence and physics evidence'],
  DRC_VIOLATION: ['review_layout', 'Inspect layout rules'],
} as const;
type Code = keyof typeof directions;
type Violation = {rule:string; count:number; summary:string};
export const K_MAX = 3;

function clip(text: string, fallback = 'Error'): string {
  const trimmed = String(text ?? '').trim();
  return [...(trimmed || fallback)].slice(0, 300).join('');
}

export function report(code:Code, message:string, attempt=1, violations:Violation[]=[], elapsed_s=0) {
  if (code === 'DRC_VIOLATION' && !violations.length) throw new Error('Missing layout violations');
  const [recommended_action, suggested_action] = attempt >= K_MAX ?
    ['human_review','Request human review'] as const : directions[code];
  const retryable = recommended_action === 'correct_schema' || recommended_action === 'review_physics';
  const status = code === 'SCHEMA_ERROR' ? 'error' : code === 'PHYSICS_ANOMALY' ? 'anomaly' : 'rejected';
  const clippedViolations = violations.map(v => ({
    rule: clip(v.rule, 'rule'),
    count: v.count,
    summary: clip(v.summary, 'violation'),
  }));
  return {status, suggested_action, elapsed_s, diagnostic:{
    code, layer:'harness', message: clip(message), attempt:Math.min(K_MAX,attempt), k_max:K_MAX, retryable, recommended_action, violations: clippedViolations
  }};
}

export class PlanningFailure extends HarnessError {
  constructor(public payload:ReturnType<typeof report>) {
    super(payload.diagnostic.code, JSON.stringify(payload));
  }
}

const CAUGHT_CODES = new Set([
  'INVALID_PLAN', 'SCHEMA_ERROR', 'GUARDRAIL_REJECTED', 'PHYSICS_ANOMALY', 'DRC_VIOLATION',
  'TOOL_BUDGET', 'TRIAL_COUNT_MISMATCH', 'MODE_MISMATCH', 'ASSET_MISMATCH', 'RUNTIME_MISMATCH',
  'CONTRACT_REQUIRED', 'EVIDENCE_REQUIRED', 'FROZEN_PLAN',
]);

// A session can correct proposals, never resubmit a running solver.
export class Corrections {
  private attempts = 0;
  terminal?: PlanningFailure;
  get count(): number { return this.attempts; }
  recordExternalError(message: string): PlanningFailure {
    if (this.terminal) return this.terminal;
    const failure = new PlanningFailure(report('SCHEMA_ERROR', message, ++this.attempts));
    if (!failure.payload.diagnostic.retryable) this.terminal = failure;
    return failure;
  }
  async run<T>(fn:()=>Promise<T>):Promise<T> {
    if (this.terminal) throw this.terminal;
    const start = performance.now();
    try { return await fn(); }
    catch (error) {
      if (!(error instanceof HarnessError) || !CAUGHT_CODES.has(error.code)) throw error;
      const d = error instanceof PlanningFailure ? error.payload.diagnostic : undefined;
      const failure = new PlanningFailure(report(d?.code ?? 'SCHEMA_ERROR', d?.message ?? error.message,
        ++this.attempts, d?.violations, (performance.now()-start)/1000));
      if (!failure.payload.diagnostic.retryable) this.terminal = failure;
      throw failure;
    }
  }
}

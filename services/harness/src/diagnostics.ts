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

export function report(code:Code, message:string, attempt=1, violations:Violation[]=[], elapsed_s=0) {
  if (code === 'DRC_VIOLATION' && !violations.length) throw new Error('Missing layout violations');
  const [recommended_action, suggested_action] = attempt >= K_MAX ?
    ['human_review','Request human review'] as const : directions[code];
  const retryable = recommended_action === 'correct_schema' || recommended_action === 'review_physics';
  const status = code === 'SCHEMA_ERROR' ? 'error' : code === 'PHYSICS_ANOMALY' ? 'anomaly' : 'rejected';
  return {status, suggested_action, elapsed_s, diagnostic:{
    code, layer:'harness', message, attempt:Math.min(K_MAX,attempt), k_max:K_MAX, retryable, recommended_action, violations
  }};
}

export class PlanningFailure extends HarnessError {
  constructor(public payload:ReturnType<typeof report>) {
    super(payload.diagnostic.code, JSON.stringify(payload));
  }
}

// A session can correct proposals, never resubmit a running solver.
export class Corrections {
  private attempts = 0;
  terminal?: PlanningFailure;
  async run<T>(fn:()=>Promise<T>):Promise<T> {
    if (this.terminal) throw this.terminal;
    const start = performance.now();
    try { return await fn(); }
    catch (error) {
      if (!(error instanceof HarnessError) || !['INVALID_PLAN','SCHEMA_ERROR','GUARDRAIL_REJECTED',
        'PHYSICS_ANOMALY','DRC_VIOLATION','TOOL_BUDGET'].includes(error.code)) throw error;
      const d = error instanceof PlanningFailure ? error.payload.diagnostic : undefined;
      const failure = new PlanningFailure(report(d?.code ?? 'SCHEMA_ERROR', d?.message ?? error.message,
        ++this.attempts, d?.violations, (performance.now()-start)/1000));
      if (!failure.payload.diagnostic.retryable) this.terminal = failure;
      throw failure;
    }
  }
}

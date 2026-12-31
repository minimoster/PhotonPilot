import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { knowledge } from '../../../packages/contracts/guardrails.mjs';
import { createDomainTools, createV2Tools } from '../src/domain-tools.js';
import { PiAdapter } from '../src/adapters/pi.js';
import { DemoAdapter } from '../src/adapters/demo.js';
import { packageInstalled, optionalImport } from '../src/adapters/common.js';
import { PlannerService } from '../src/service.js';
import { parseRequest, validateV2 } from '../src/schema.js';
import { report, PlanningFailure } from '../src/diagnostics.js';
import type { PlanRequest } from '../src/types.js';

const cases = JSON.parse(readFileSync(new URL('../../../benchmarks/photonbench_mini/class_c.json',import.meta.url),'utf8'));
const request: PlanRequest = {run_id:'pdk', request:'test guardrails', runtime:'demo', workflow:'improve',
  execution_mode:'demo', budget:{max_trials:3,timeout_seconds:300}, spec_version:'2.0'};
function base(){
  const spec = structuredClone(cases.pml);
  delete spec.solver_settings;
  return spec;
}

test('Class C and custom PDK', () => {
  for (const spec of Object.values(cases) as any[]) {
    const before = structuredClone(spec);
    assert.throws(()=>validateV2(spec,request), /GUARDRAIL_REJECTED/);
    assert.deepEqual(spec,before);
  }
  const spec=base();
  spec.project_source.pdk={...knowledge().limits,min_width_nm:450};
  validateV2(spec,request);
  for (const min_width_nm of [550,10]) {
    spec.project_source.pdk.min_width_nm=min_width_nm;
    assert.throws(()=>validateV2(spec,request),/GUARDRAIL_REJECTED/);
  }
  spec.project_source.pdk={};
  assert.throws(()=>validateV2(spec,request),/SCHEMA_ERROR/);
});

test('H2 unit conversion, M1 custom stack, and M3 cross-layer parity', () => {
  const strip = base();
  strip.parameters = [{ name: 'width', target_object: 'core', property: 'x span', unit: 'um' }];
  strip.candidates = [{ id: 'a', values: { width: 50 } }];
  assert.throws(() => validateV2(strip, request), /GUARDRAIL_REJECTED/);
  strip.candidates[0].values.width = 0.5;
  validateV2(strip, request);
  strip.parameters[0].unit = 'W';
  assert.throws(() => validateV2(strip, request), /SCHEMA_ERROR/);

  const mmi = base();
  mmi.device_pack = 'mmi_splitter';
  mmi.project_source.builder_id = 'mmi_splitter';
  mmi.parameters = [{ name: 'mmi_length', target_object: 'mmi', property: 'x span', unit: 'µm' }];
  mmi.candidates = [{ id: 'a', values: { mmi_length: 999999 } }];
  assert.throws(() => validateV2(mmi, request), /GUARDRAIL_REJECTED/);

  const heat = base();
  heat.engine = 'heat';
  heat.device_pack = 'thermal_phase_shifter';
  heat.project_source.builder_id = 'tin_top_heater';
  heat.parameters = [{ name: 'heater_power_mw', target_object: 'heater', property: 'power', unit: 'W' }];
  heat.candidates = [{ id: 'a', values: { heater_power_mw: 1000 } }];
  assert.throws(() => validateV2(heat, request), /GUARDRAIL_REJECTED/);
  heat.candidates[0].values.heater_power_mw = 0.05;
  validateV2(heat, request);
  heat.parameters[0].unit = 'nm';
  assert.throws(() => validateV2(heat, request), /SCHEMA_ERROR/);

  // M1 custom stack
  const custom = base();
  custom.project_source.stack_id = 'custom';
  custom.project_source.pdk = {
    ...knowledge().limits,
    stack: { stack_id: 'lnoi_300nm', core_material: 'LiNbO3', clad_material: 'SiO2', core_thickness_nm: 300, n_core_1550: 2.21, n_clad_1550: 1.444, dn_dt: 3.3e-5, etch_nm: 150 },
  };
  custom.goals_v2 = [{ id: 'idx', metric: 'neff', comparator: 'gte', threshold: 2.0 }];
  validateV2(custom, request);
  custom.goals_v2[0].threshold = 2.5;
  assert.throws(() => validateV2(custom, request), /GUARDRAIL_REJECTED/);
  custom.goals_v2[0].threshold = 2.0;
  custom.project_source.pdk.stack.n_core_1550 = 1.4;
  assert.throws(() => validateV2(custom, request), /GUARDRAIL_REJECTED/);
  custom.project_source.pdk.stack.n_core_1550 = 2.21;
  custom.project_source.stack_id = 'soi_220nm';
  assert.throws(() => validateV2(custom, request), /SCHEMA_ERROR/);

  // M3(a) & M3(c)
  const both = base();
  both.parameters[0].bounds = [400, 600];
  both.candidates[0].values.width = 700;
  both.goals_v2 = [{ id: 'idx', metric: 'neff', comparator: 'gte', threshold: 5 }];
  assert.throws(() => validateV2(both, request), /GUARDRAIL_REJECTED/);

  for (const metric of ['modal_IL_max_db', 'native_T_EL_max_db']) {
    const neg = base();
    neg.goals_v2 = [{ id: 'mmi', metric, comparator: 'lte', threshold: -0.1 }];
    assert.throws(() => validateV2(neg, request), /GUARDRAIL_REJECTED/);
  }
  const noBounds = base();
  delete noBounds.parameters[0].bounds;
  validateV2(noBounds, request);

  // Devin audit H1: solver-recognized width aliases (w, wg_width) cannot bypass guardrails.
  for (const alias of ['w', 'wg_width']) {
    const a = base();
    a.parameters = [{ name: alias, target_object: 'core', property: 'x span', unit: 'nm' }];
    a.candidates = [{ id: 'a', values: { [alias]: 10 } }];
    assert.throws(() => validateV2(a, request), /GUARDRAIL_REJECTED/);
    a.parameters[0].unit = 'W';
    assert.throws(() => validateV2(a, request), /SCHEMA_ERROR/);
  }

  // Devin audit H3: L1_fast_physics deterministically rejected on sin_400nm and custom stacks.
  for (const stack_id of ['sin_400nm', 'custom']) {
    const l1 = base();
    l1.fidelity_tier = 'L1_fast_physics';
    l1.max_cost_units = 10;
    l1.project_source.stack_id = stack_id;
    assert.throws(() => validateV2(l1, request), /GUARDRAIL_REJECTED/);
  }
  const l1Soi = base();
  l1Soi.fidelity_tier = 'L1_fast_physics';
  l1Soi.max_cost_units = 10;
  l1Soi.project_source.stack_id = 'soi_220nm';
  validateV2(l1Soi, request);

  // Devin audit M1: core_thickness_nm=100 omitting etch/slab passes; whitespace-only core_material fails SCHEMA_ERROR.
  const thin = base();
  thin.project_source.stack_id = 'custom';
  thin.project_source.pdk = {
    ...knowledge().limits,
    stack: { core_material: 'SiN-thin', clad_material: 'SiO2', core_thickness_nm: 100, n_core_1550: 2.0, n_clad_1550: 1.444, dn_dt: 2.45e-5 },
  };
  validateV2(thin, request);
  thin.project_source.pdk.stack.core_material = '   ';
  assert.throws(() => validateV2(thin, request), /SCHEMA_ERROR/);
});

test('refusal and third failed proposal latch across later calls', async () => {
  for(const physical of [true,false]){
    const domain=await createV2Tools(request,new AbortController().signal);
    const call=(name:string,args:unknown)=>domain.tools.find(t=>t.name===name)!.execute('test',args);
    const read=await call('read_simulation_contract',{});
    assert.deepEqual(JSON.parse(read.content[0]!.text).pdk,knowledge());
    for(let i=1;i<=(physical?1:3);i++){
      await assert.rejects(call('propose_experiment',{summary:'plan',spec:physical?cases.energy:{}}),
        (error: PlanningFailure) => error.payload.diagnostic.attempt===i &&
        error.payload.diagnostic.retryable===(!physical && i<3));
    }
    const action=physical?/reject_and_replan/:/human_review/;
    await assert.rejects(call('propose_experiment',{summary:'changed',spec:base()}),action);
    assert.throws(domain.result,action);
  }
});

test('M2 v1 Corrections catches TRIAL_COUNT_MISMATCH and latches human_review at attempt 3', async () => {
  const v1Req: PlanRequest = {
    run_id: 'v1-m2', request: 'sweep', runtime: 'pi', workflow: 'improve',
    execution_mode: 'demo', budget: { max_trials: 12, timeout_seconds: 300 },
  };
  const valid = await new DemoAdapter().plan(v1Req, new AbortController().signal);
  const domain = createDomainTools(v1Req, new AbortController().signal);
  const call = (name: string, args: unknown) => domain.tools.find(t => t.name === name)!.execute('m2', args);
  await call('read_simulation_contract', {});
  const bad = { summary: valid.summary, spec: { ...valid.spec, max_trials: 3 } };
  for (let i = 1; i <= 3; i++) {
    await assert.rejects(call('propose_experiment', bad), (err: PlanningFailure) =>
      err instanceof PlanningFailure &&
      err.payload.diagnostic.code === 'SCHEMA_ERROR' &&
      err.payload.diagnostic.attempt === i &&
      err.payload.diagnostic.retryable === (i < 3) &&
      err.payload.diagnostic.recommended_action === (i < 3 ? 'correct_schema' : 'human_review'));
  }
  await assert.rejects(call('propose_experiment', { summary: valid.summary, spec: valid.spec }), /human_review/);
  assert.throws(domain.result, /human_review/);
});

test('H1 real Pi createAgentSession routes malformed proposals into Corrections and latches human_review on attempt 3', { skip: !packageInstalled('@earendil-works/pi-coding-agent') }, async t => {
  const sdk = await optionalImport('@earendil-works/pi-coding-agent');
  const ai = await optionalImport('@earendil-works/pi-ai');
  const env = { ENABLE_PI: '1', PI_PROVIDER: 'anthropic', PI_MODEL: 'selected-from-local-catalog', PI_API_KEY: 'offline-test-key-not-a-real-credential', HARNESS_TOKEN: 'internal-control-secret' };
  const originalCreate = sdk.ModelRuntime.create.bind(sdk.ModelRuntime);
  t.mock.method(sdk.ModelRuntime, 'create', async (options: unknown) => {
    const runtime = await originalCreate(options);
    env.PI_MODEL = runtime.getModels('anthropic')[0].id;
    return runtime;
  });
  const goodSpec = base();
  const seenToolResults: any[] = [];
  let turns = 0;
  let abortedAtTurn = 0;
  t.mock.method(sdk.ModelRuntime.prototype, 'streamSimple', (model: any, context: any, options?: { signal?: AbortSignal }) => {
    const toolResults = context.messages.filter((m: any) => m.role === 'toolResult' && m.toolName === 'propose_experiment');
    for (const tr of toolResults.slice(seenToolResults.length)) seenToolResults.push(tr);
    const stream = ai.createAssistantMessageEventStream();
    if (options?.signal?.aborted) {
      abortedAtTurn = turns;
      const errMsg = { role: 'assistant', content: [], api: model.api, provider: model.provider, model: model.id, usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: 'aborted', errorMessage: 'aborted', timestamp: Date.now() };
      stream.push({ type: 'error', reason: 'aborted', error: errMsg });
      return stream;
    }
    turns++;
    const content = turns === 1
      ? [{ type: 'toolCall', id: 'c1', name: 'read_simulation_contract', arguments: {} }]
      : turns <= 4
        ? [{ type: 'toolCall', id: 'c' + turns, name: 'propose_experiment', arguments: { summary: 'bad-' + turns, spec: {} } }]
        : [{ type: 'toolCall', id: 'c5', name: 'propose_experiment', arguments: { summary: 'valid-attempt-4', spec: goodSpec } }];
    const stopReason = 'toolUse';
    const message = { role: 'assistant', content, api: model.api, provider: model.provider, model: model.id, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason, timestamp: Date.now() };
    stream.push({ type: 'start', partial: message });
    stream.push({ type: 'done', reason: stopReason, message });
    return stream;
  });

  const req = parseRequest({ ...request, runtime: 'pi' });
  await assert.rejects(
    new PlannerService(env, { adapters: [new PiAdapter(env)] }).plan(req),
    (err: unknown) => {
      assert(err instanceof PlanningFailure);
      assert.equal(err.payload.diagnostic.code, 'SCHEMA_ERROR');
      assert.equal(err.payload.diagnostic.attempt, 3);
      assert.equal(err.payload.diagnostic.k_max, 3);
      assert.equal(err.payload.diagnostic.retryable, false);
      assert.equal(err.payload.diagnostic.recommended_action, 'human_review');
      assert.doesNotMatch(err.payload.suggested_action, /\d/);
      return true;
    },
  );
  // Turn 1: read_simulation_contract; Turns 2, 3, 4: 3 malformed proposals; Turn 5 aborted before execution.
  assert.equal(turns, 4);
  assert.equal(abortedAtTurn, 4);
  assert.equal(seenToolResults.length, 3);
  for (let i = 0; i < seenToolResults.length; i++) {
    const parsed = JSON.parse(seenToolResults[i].content[0].text);
    assert.equal(parsed.diagnostic.code, 'SCHEMA_ERROR');
    assert.equal(parsed.diagnostic.attempt, i + 1);
    assert.equal(parsed.diagnostic.retryable, i < 2);
    assert.equal(parsed.diagnostic.recommended_action, i < 2 ? 'correct_schema' : 'human_review');
    assert.doesNotMatch(parsed.suggested_action, /\d/);
  }
});

test('directions never reflect numbers or layout summaries and messages clip at 300 chars',()=>{
  for(const code of ['SCHEMA_ERROR','PHYSICS_ANOMALY','GUARDRAIL_REJECTED','DRC_VIOLATION'] as const){
    const out=report(code,'x'.repeat(500),1,[{rule:'r'.repeat(400),count:2,summary:'s'.repeat(400)}]);
    assert.equal(out.diagnostic.code,code);
    assert.doesNotMatch(out.suggested_action,/\d/);
    assert.equal([...out.diagnostic.message].length, 300);
    assert.equal([...out.diagnostic.violations[0]!.rule].length, 300);
    assert.equal([...out.diagnostic.violations[0]!.summary].length, 300);
  }
});

test('Femwell is explicit and accepts only an unscoped SOI strip modal goal', () => {
  const spec = base();
  Object.assign(spec, { solver_backend: 'l1_femwell', fidelity_tier: 'L1_fast_physics', max_cost_units: 10 });
  spec.goals_v2 = [{ id: 'index', metric: 'neff', comparator: 'gte', threshold: 2 }];
  assert.equal(validateV2(spec, request).solver_backend, 'l1_femwell');
  spec.goals_v2[0].band_nm = [1540, 1560];
  assert.throws(() => validateV2(spec, request), /GUARDRAIL_REJECTED/);
});

test('solver_backend is optional, stack-aware and never silently replaced', () => {
  const spec = base();
  const validate = () => validateV2(spec, request);
  const rejects = (pattern: RegExp) => assert.throws(validate, pattern);
  spec.solver_backend = undefined;
  assert.equal(validate().solver_backend, undefined);
  spec.solver_backend = 'l0_analytic\n';
  rejects(/SCHEMA_ERROR/);
  spec.solver_backend = 'l1_scipy_fdms';
  spec.fidelity_tier = 'L1_fast_physics';
  delete spec.max_cost_units;
  rejects(/SCHEMA_ERROR/);
  spec.max_cost_units = 9;
  rejects(/GUARDRAIL_REJECTED/);
  spec.max_cost_units = 10;
  spec.solver_backend = 'l1_scipy_fdms';
  assert.equal(validate().solver_backend, spec.solver_backend);
  spec.project_source.stack_id = 'sin_400nm';
  rejects(/GUARDRAIL_REJECTED/);
  spec.project_source.stack_id = 'soi_220nm';
  for (const id of ['l1_femwell', 'l1_scipy_fvm', 'l2_lumerical_native', 'unknown', 'l0_analytic']) {
    spec.solver_backend = id;
    rejects(/GUARDRAIL_REJECTED/);
  }
  for (const id of [null, '', 0, 'BAD']) {
    spec.solver_backend = id;
    rejects(/SCHEMA_ERROR/);
  }
});

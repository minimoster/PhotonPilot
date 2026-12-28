import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { knowledge } from '../../../packages/contracts/guardrails.mjs';
import { createV2Tools } from '../src/domain-tools.js';
import { validateV2 } from '../src/schema.js';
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

test('directions never reflect numbers or layout summaries',()=>{
  for(const code of ['SCHEMA_ERROR','PHYSICS_ANOMALY','GUARDRAIL_REJECTED','DRC_VIOLATION'] as const){
    const out=report(code,'value 500',1,[{rule:'spacing',count:2,summary:'500'}]);
    assert.equal(out.diagnostic.code,code);
    assert.doesNotMatch(out.suggested_action,/\d/);
  }
});

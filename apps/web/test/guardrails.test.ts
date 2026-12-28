import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { knowledge } from '../../../packages/contracts/guardrails.mjs';
import { validateSpecV2Draft } from '../src/lab-data.ts';

test('draft uses the Class C fixtures and the same PDK limits',()=>{
  const cases=JSON.parse(readFileSync(new URL('../../../benchmarks/photonbench_mini/class_c.json',import.meta.url),'utf8'));
  const validate=(spec:any)=>validateSpecV2Draft(spec,spec,{max_trials:3,timeout_seconds:300});
  for(const spec of Object.values(cases)){
    const before=structuredClone(spec);
    assert.match(validate(spec).errors.join(' '),/GUARDRAIL_REJECTED/);
    assert.deepEqual(spec,before);
  }
  const spec=cases.pml;
  delete spec.solver_settings;
  spec.project_source.pdk={...knowledge().limits,min_width_nm:450};
  assert.deepEqual(validate(spec).errors,[]);
  for(const min_width_nm of [550,10]){
    spec.project_source.pdk.min_width_nm=min_width_nm;
    assert.match(validate(spec).errors.join(' '),/GUARDRAIL_REJECTED/);
  }
  spec.project_source.pdk={};
  assert.match(validate(spec).errors.join(' '),/SCHEMA_ERROR/);
});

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
  const spec=structuredClone(cases.pml);
  delete spec.solver_settings;
  spec.project_source.pdk={...knowledge().limits,min_width_nm:450};
  assert.deepEqual(validate(spec).errors,[]);
  for(const min_width_nm of [550,10]){
    spec.project_source.pdk.min_width_nm=min_width_nm;
    assert.match(validate(spec).errors.join(' '),/GUARDRAIL_REJECTED/);
  }
  spec.project_source.pdk={};
  assert.match(validate(spec).errors.join(' '),/SCHEMA_ERROR/);

  // H2: Same-dimension unit conversion & incompatible units
  const strip=structuredClone(cases.pml);
  delete strip.solver_settings;
  strip.parameters=[{name:'width',target_object:'core',property:'x span',unit:'um'}];
  strip.candidates=[{id:'a',values:{width:50}}];
  assert.match(validate(strip).errors.join(' '),/GUARDRAIL_REJECTED/);
  strip.candidates[0].values.width=0.5;
  assert.deepEqual(validate(strip).errors,[]);
  strip.parameters[0].unit='W';
  assert.match(validate(strip).errors.join(' '),/SCHEMA_ERROR/);

  const mmi=structuredClone(cases.pml);
  delete mmi.solver_settings;
  mmi.device_pack='mmi_splitter';
  mmi.project_source.builder_id='mmi_splitter';
  mmi.parameters=[{name:'mmi_length',target_object:'mmi',property:'x span',unit:'µm'}];
  mmi.candidates=[{id:'a',values:{mmi_length:999999}}];
  assert.match(validate(mmi).errors.join(' '),/GUARDRAIL_REJECTED/);

  const heat=structuredClone(cases.pml);
  delete heat.solver_settings;
  heat.engine='heat';
  heat.device_pack='thermal_phase_shifter';
  heat.project_source.builder_id='tin_top_heater';
  heat.parameters=[{name:'heater_power_mw',target_object:'heater',property:'power',unit:'W'}];
  heat.candidates=[{id:'a',values:{heater_power_mw:1000}}];
  assert.match(validate(heat).errors.join(' '),/GUARDRAIL_REJECTED/);

  // M1: Custom PDK stack & M3(c) native MMI loss_db
  const custom=structuredClone(cases.pml);
  delete custom.solver_settings;
  custom.project_source.stack_id='custom';
  custom.project_source.pdk={
    ...knowledge().limits,
    stack:{stack_id:'lnoi_300nm',core_material:'LiNbO3',clad_material:'SiO2',core_thickness_nm:300,n_core_1550:2.21,n_clad_1550:1.444,dn_dt:3.3e-5,etch_nm:150},
  };
  custom.goals_v2=[{id:'idx',metric:'neff',comparator:'gte',threshold:2.5}];
  assert.match(validate(custom).errors.join(' '),/GUARDRAIL_REJECTED/);
  custom.goals_v2=[{id:'idx',metric:'neff',comparator:'gte',threshold:2.0}];
  assert.deepEqual(validate(custom).errors,[]);

  const negLoss=structuredClone(cases.pml);
  delete negLoss.solver_settings;
  negLoss.goals_v2=[{id:'mmi',metric:'modal_IL_max_db',comparator:'lte',threshold:-0.1}];
  assert.match(validate(negLoss).errors.join(' '),/GUARDRAIL_REJECTED/);
});

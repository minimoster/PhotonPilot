import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { knowledge, preflight, resolveBackend } from '../../../packages/contracts/guardrails.mjs';
import { validateSpecV2Draft } from '../src/lab-data.ts';

test('Femwell only accepts a single SOI strip modal trial', () => {
  const { pml: s } = JSON.parse(readFileSync(new URL('../../../benchmarks/photonbench_mini/class_c.json', import.meta.url), 'utf8'));
  Object.assign(s, { solver_backend: 'l1_femwell', fidelity_tier: 'L1_fast_physics',
    max_cost_units: 10, solver_settings: { mesh_nm: 20, boundary_um: 2 } });
  s.goals_v2[0].metric = 'neff';
  s.goals_v2[0].threshold = 3;
  assert.equal(preflight(s), null);
  for (const bad of [{ solver_settings: { boundary_condition: 'PML' } }, { max_trials: 2 },
    { device_pack: 'rib_waveguide' }, { engine: 'mode_eme' }, { port_mappings: [{ mode_index: 2 }] },
    { project_source: { ...s.project_source, stack_id: 'sin_400nm' } }]) {
    assert.equal(preflight({ ...s, ...bad })?.code, 'GUARDRAIL_REJECTED');
  }
});

test('Femwell validates effective default and explicit cross-section dimensions', () => {
  const { pml: original } = JSON.parse(readFileSync(new URL('../../../benchmarks/photonbench_mini/class_c.json', import.meta.url), 'utf8'));
  const s = { ...original, solver_backend: 'l1_femwell', fidelity_tier: 'L1_fast_physics', max_cost_units: 10,
    solver_settings: { mesh_nm: 20, boundary_um: 2 },
    parameters: [{ name: 'height', target_object: 'core', property: 'z span', unit: 'nm', bounds: [100, 300] }],
    candidates: [{ ...original.candidates[0], values: { height: 220 } }],
    goals_v2: [{ ...original.goals_v2[0], metric: 'neff', comparator: 'gte', threshold: 2 }] };
  assert.equal(preflight(s), null);
  const pdk = { ...knowledge().limits, min_width_nm: 550 };
  assert.equal(preflight({ ...s, project_source: { ...s.project_source, pdk } })?.code, 'GUARDRAIL_REJECTED');
  assert.equal(preflight({ ...s, project_source: { ...s.project_source,
    pdk: { ...knowledge().limits, min_feature_nm: 230 } } })?.code, 'GUARDRAIL_REJECTED');
  const width = { ...s, project_source: { ...s.project_source, pdk },
    parameters: [{ ...s.parameters[0], name: 'width', property: 'x span', bounds: [200, 1000] }],
    candidates: [{ ...s.candidates[0], values: { width: 560 } }] };
  assert.equal(preflight(width), null);
  assert.equal(preflight({ ...width, candidates: [{ ...width.candidates[0], values: { width: 500 } }] })?.code,
    'GUARDRAIL_REJECTED');
});

test('Femwell TE fraction rejects only unreachable directional targets', () => {
  const { pml: original } = JSON.parse(readFileSync(new URL('../../../benchmarks/photonbench_mini/class_c.json', import.meta.url), 'utf8'));
  const s = { ...original, solver_backend: 'l1_femwell', fidelity_tier: 'L1_fast_physics', max_cost_units: 10,
    solver_settings: { mesh_nm: 20, boundary_um: 2 },
    goals_v2: [{ ...original.goals_v2[0], metric: 'te_fraction' }] };
  for (const [comparator, threshold, valid] of [
    ['gte', 0.9, true], ['gte', 0, true], ['gte', 1, true], ['lte', 0, true], ['lte', 1, true],
    ['gte', -0.1, true], ['lte', 1.1, true], ['gte', 1.1, false], ['lte', -0.1, false],
  ] as const) {
    const issue = preflight({ ...s, goals_v2: [{ ...s.goals_v2[0], comparator, threshold }] });
    assert.equal(issue?.code ?? null, valid ? null : 'GUARDRAIL_REJECTED', `${comparator} ${threshold}`);
  }
});

test('shared preflight restricts explicit SAX to the SOI MZI builder', () => {
  const project_source = { mode: 'parameterized_builder', builder_id: 'thermo_optic_mzi_switch', stack_id: 'soi_220nm' };
  const spec = { project_source, solver_backend: 'l1_sax_jax', device_pack: 'interconnect_circuit',
    engine: 'interconnect', fidelity_tier: 'L1_fast_physics', execution_mode: 'demo' };
  assert.equal(resolveBackend(spec).backend_id, 'l1_sax_jax');
  const plan = { ...spec, max_trials: 2, max_cost_units: 20, wavelength_nm: { start: 1545, stop: 1555, points: 5 },
    parameters: [{ name: 'power_mw', unit: 'mW' }], candidates: [{ values: { power_mw: 5 } }],
    corners: [{ id: 'nominal', offsets: {} }, { id: 'hot', offsets: { power_mw: 0 } }],
    goals_v2: [{ metric: 'insertion_loss_db', comparator: 'lte', threshold: 4 }],
    upstream_artifacts: [{ role: 'sparam_compact_model', asset_id: 'splitter' }] };
  assert.equal(preflight(plan), null);
  assert.equal(preflight({ ...plan, upstream_artifacts: [] })?.code, 'GUARDRAIL_REJECTED');
  assert.equal(preflight({ ...plan, corners: [{ id: 'hot', offsets: { power_mw: 5 } }] })?.code, 'GUARDRAIL_REJECTED');
  for (const change of [{ builder_id: 'wdm_ring_bank' }, { stack_id: 'sin_400nm' }]) {
    assert.equal(resolveBackend({ ...spec, project_source: { ...project_source, ...change } }).code, 'GUARDRAIL_REJECTED');
  }
  assert.equal(resolveBackend({ ...spec, device_pack: 'microring_resonator' }).code, 'GUARDRAIL_REJECTED');
});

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

  // Devin audit H1: width aliases w and wg_width
  for(const alias of ['w','wg_width']){
    const a=structuredClone(cases.pml);
    delete a.solver_settings;
    a.parameters=[{name:alias,target_object:'core',property:'x span',unit:'nm'}];
    a.candidates=[{id:'a',values:{[alias]:10}}];
    assert.match(validate(a).errors.join(' '),/GUARDRAIL_REJECTED/);
    a.parameters[0].unit='W';
    assert.match(validate(a).errors.join(' '),/SCHEMA_ERROR/);
  }

  // Devin audit H3: L1_fast_physics on non-soi_220nm stacks
  for(const stack_id of ['sin_400nm','custom']){
    const l1=structuredClone(cases.pml);
    delete l1.solver_settings;
    l1.fidelity_tier='L1_fast_physics';
    l1.max_cost_units=10;
    l1.project_source.stack_id=stack_id;
    assert.match(validate(l1).errors.join(' '),/GUARDRAIL_REJECTED/);
  }

  // Devin audit M1: core_thickness_nm=100 omitting etch/slab and whitespace-only core_material
  const thin=structuredClone(cases.pml);
  delete thin.solver_settings;
  thin.project_source.stack_id='custom';
  thin.project_source.pdk={
    ...knowledge().limits,
    stack:{core_material:'SiN-thin',clad_material:'SiO2',core_thickness_nm:100,n_core_1550:2.0,n_clad_1550:1.444,dn_dt:2.45e-5},
  };
  assert.deepEqual(validate(thin).errors,[]);
  thin.project_source.pdk.stack.core_material='   ';
  assert.match(validate(thin).errors.join(' '),/SCHEMA_ERROR/);
});

test('solver_backend is optional, stack-aware and never silently replaced', () => {
  const cases = JSON.parse(readFileSync(new URL('../../../benchmarks/photonbench_mini/class_c.json',import.meta.url),'utf8'));
  const spec = structuredClone(cases.pml);
  delete spec.solver_settings;
  const validate = () => validateSpecV2Draft(spec, spec, {max_trials: 1, timeout_seconds: 300, max_cost_units: 100});
  const rejects = (pattern: RegExp) => assert.match(validate().errors.join(' '), pattern);
  spec.solver_backend = undefined;
  assert.deepEqual(validate().errors, []);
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
  assert.deepEqual(validate().errors, []);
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

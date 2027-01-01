import catalog from './pdk-guardrails.v1.json' with { type: 'json' };
import experiment from './experiment.v2.schema.json' with { type: 'json' };

export function knowledge() {
  return structuredClone(catalog);
}

const schema = { code: 'SCHEMA_ERROR', message: 'Invalid PDK or experiment fields' };
const reject = message => ({ code: 'GUARDRAIL_REJECTED', message });
const dimensions = new Map([
  ['nm', ['length', 1]],
  ['um', ['length', 1000]],
  ['µm', ['length', 1000]],
  ['μm', ['length', 1000]],
  ['m', ['length', 1e9]],
  ['mW', ['power', 1]],
  ['W', ['power', 1000]],
  ['deg', ['angle', 1]],
  ['rad', ['angle', 180 / Math.PI]],
  ['1', ['dimless', 1]],
  ['unitless', ['dimless', 1]],
  ['K', ['temp', 1]],
]);

function convertUnit(value, fromUnit, toUnit) {
  if (fromUnit === toUnit) return value;
  const src = dimensions.get(fromUnit);
  const dst = dimensions.get(toUnit);
  if (!src || !dst || src[0] !== dst[0]) return null;
  return value * (src[1] / dst[1]);
}

export function canonicalParam(devicePack, name) {
  const pack = catalog.packs[devicePack];
  if (pack && Object.hasOwn(pack, name)) return name;
  const mapped = Object.hasOwn(catalog.param_aliases, name) ? catalog.param_aliases[name] : name;
  if (pack && Object.hasOwn(pack, mapped)) return mapped;
  const packAliases = catalog.pack_param_aliases[devicePack];
  if (packAliases && Object.hasOwn(packAliases, mapped)) return packAliases[mapped];
  return mapped;
}

const stackSchema = experiment.properties.project_source.properties.pdk.properties.stack;
const limitKeys = Object.keys(catalog.limits);
const stackRequired = new Set(stackSchema.required);
const stackAllowed = new Set(Object.keys(stackSchema.properties));
const stackStrings = new Set(['stack_id', 'core_material', 'clad_material', 'upper_material']);
const stackPositive = new Set(['core_thickness_nm', 'box_thickness_nm', 'clad_thickness_nm', 'nominal_width_nm']);
const stackNonNeg = new Set(['slab_thickness_nm', 'base_loss_db_cm', 'etch_nm']);
const stackGtOne = new Set(['n_core_1550', 'n_clad_1550', 'ng_core_1550']);

function mergeAndValidateCustomStack(base, cs) {
  if (!cs || typeof cs !== 'object' || Array.isArray(cs)) return { error: schema };
  for (const key of Object.keys(cs)) {
    if (!stackAllowed.has(key)) return { error: schema };
  }
  for (const key of stackRequired) {
    if (!Object.hasOwn(cs, key)) return { error: schema };
  }
  for (const [key, val] of Object.entries(cs)) {
    if (stackStrings.has(key)) {
      if (typeof val !== 'string' || !val.trim() || [...val].length > 160) return { error: schema };
    } else {
      if (!Number.isFinite(val)) return { error: schema };
      if (stackPositive.has(key) && val <= 0) return { error: schema };
      if (stackNonNeg.has(key) && val < 0) return { error: schema };
      if (stackGtOne.has(key) && val <= 1) return { error: schema };
    }
  }
  const merged = { ...base, ...cs };
  const h = merged.core_thickness_nm;
  const hasEtch = Object.hasOwn(cs, 'etch_nm');
  const hasSlab = Object.hasOwn(cs, 'slab_thickness_nm');
  if (!hasEtch && !hasSlab) {
    merged.slab_thickness_nm = 0;
    merged.etch_nm = h;
  } else if (hasEtch && !hasSlab) {
    merged.slab_thickness_nm = h - cs.etch_nm;
  } else if (!hasEtch && hasSlab) {
    merged.etch_nm = h - cs.slab_thickness_nm;
  }
  if (!Object.hasOwn(cs, 'ng_core_1550')) {
    merged.ng_core_1550 = merged.n_core_1550 - 1.55 * merged.dn_dlambda_um;
  }
  if (merged.n_core_1550 <= merged.n_clad_1550) return { error: reject('stack index contrast') };
  if (merged.etch_nm < 0 || merged.etch_nm > h) return { error: reject('stack etch depth') };
  if (merged.slab_thickness_nm < 0 || merged.slab_thickness_nm >= h) return { error: reject('stack slab thickness') };
  if (merged.etch_nm + merged.slab_thickness_nm > h + 1e-9) return { error: reject('stack thickness') };
  if (merged.ng_core_1550 <= 1 || merged.ng_core_1550 < merged.n_clad_1550) return { error: reject('stack group index') };
  return { material: merged };
}

export function resolveBackend(s) {
  const native = s.execution_mode === 'lumerical';
  const tier = s.fidelity_tier === undefined ? (native ? 'L2_high_fidelity_lumerical' : 'L0_analytic') : s.fidelity_tier;
  if (!experiment.properties.execution_mode.enum.includes(s.execution_mode) ||
      !experiment.properties.fidelity_tier.enum.includes(tier) ||
      !experiment.properties.engine.enum.includes(s.engine)) return schema;
  const id = s.solver_backend;
  if (id !== undefined &&
      (typeof id !== 'string' || !/^[a-z][a-z0-9_]{0,63}$/.test(id))) return schema;
  const source = s.project_source ?? {};
  const stack = source.stack_id === undefined ? 'soi_220nm' : source.stack_id;
  if (!experiment.properties.project_source.properties.stack_id.enum.includes(stack)) return schema;
  const matches = Object.entries(catalog.solver_backends).filter(([key, entry]) =>
    (id === undefined ? entry.default : key === id) && entry.enabled &&
    entry.tier === tier && entry.engines.includes(s.engine) && entry.stacks.includes(stack) &&
    (!entry.device_pack || (entry.device_pack === s.device_pack && entry.builder_id === source.builder_id &&
      source.mode === 'parameterized_builder' && source.stack_id === stack)) &&
    (!entry.uploaded_only_stacks?.includes(stack) || source.mode === 'uploaded_asset'));
  if (matches.length !== 1 || native !== (tier === 'L2_high_fidelity_lumerical')) {
    return reject('Unsupported solver_backend, engine, tier, mode or stack');
  }
  return { backend_id: matches[0][0], fidelity_tier: tier };
}

// Shared browser and harness rules. Structural errors are handled by each caller too.
export function preflight(s) {
  const source = s?.project_source;
  if (!source || !Array.isArray(s.parameters) || !Array.isArray(s.candidates) ||
      !Array.isArray(s.corners) || !Array.isArray(s.goals_v2)) return schema;
  const stackId = source.stack_id === undefined ? 'soi_220nm' : source.stack_id;
  const isCustom = stackId === 'custom';
  const baseStack = isCustom ? 'soi_220nm' : stackId;
  if (!Object.hasOwn(catalog.stacks, baseStack)) return schema;
  let material = catalog.stacks[baseStack];

  let l = catalog.limits;
  if (source.pdk !== undefined) {
    const pdk = source.pdk;
    if (!pdk || typeof pdk !== 'object' || Array.isArray(pdk)) return schema;
    const keys = Object.keys(pdk);
    const hasStack = Object.hasOwn(pdk, 'stack');
    if (keys.length !== limitKeys.length + (hasStack ? 1 : 0)) return schema;
    for (const key of limitKeys) {
      if (!Object.hasOwn(pdk, key) || !Number.isFinite(pdk[key]) || pdk[key] <= 0) return schema;
    }
    if (hasStack) {
      if (!isCustom) return schema;
      const resolved = mergeAndValidateCustomStack(material, pdk.stack);
      if (resolved.error) return resolved.error;
      material = resolved.material;
    }
    for (const [key, base] of Object.entries(catalog.limits)) {
      if (key.startsWith('min_') ? pdk[key] < base : pdk[key] > base) return reject('PDK relaxation');
    }
    l = pdk;
  }

  if ((s.fidelity_tier === undefined) !== (s.max_cost_units === undefined)) return schema;
  const issue = resolveBackend(s);
  if (issue.code) return issue;
  if (issue.backend_id === 'l1_sax_jax' && (s.upstream_artifacts?.length !== 1 ||
      s.upstream_artifacts[0]?.role !== 'sparam_compact_model' || !(s.wavelength_nm?.points >= 2) ||
      !Array.isArray(s.port_mappings ?? []) || (s.port_mappings ?? []).some(m => !m || (m.mode_index ?? 1) !== 1)))
    return reject('SAX MZI requires one upstream splitter, TE0 and at least two wavelengths');
  const cap = s.max_cost_units;
  if (cap !== undefined) {
    if (!Number.isInteger(cap) || cap < 1 || cap > 1000000) return schema;
    const rate = { L0_analytic: 1, L1_fast_physics: 10, L2_high_fidelity_lumerical: 100 }[issue.fidelity_tier];
    if (s.max_trials * rate > cap) return reject('Insufficient max_cost_units for fidelity tier');
  }

  const w = s.wavelength_nm;
  if (l.min_wavelength_nm > l.max_wavelength_nm ||
      w && (w.start < l.min_wavelength_nm || w.stop > l.max_wavelength_nm)) return reject('dispersion');
  const k = s.solver_settings ?? {};
  const femwell = issue.backend_id === 'l1_femwell';
  if (femwell && (s.max_trials !== 1 || s.upstream_artifacts?.length || s.port_mappings?.length ||
      s.source_asset_id || source.asset_id || s.goals_v2.some(g => !['neff', 'te_fraction'].includes(g.metric) ||
        g.band_nm || g.port_in || g.port_out) ||
      Object.keys(k).some(key => !['mesh_nm', 'boundary_um', 'boundary_condition', 'num_modes'].includes(key)) ||
      (k.boundary_condition ?? 'Metal') !== 'Metal' || (k.num_modes ?? 2) !== 2 ||
      k.mesh_nm < 10 || (k.mesh_nm ?? 20) > Math.min(40, l.max_mesh_nm) ||
      (k.mesh_nm ?? 20) * material.n_core_1550 * l.min_ppw > w?.start ||
      (k.boundary_um ?? 2) < Math.max(1, l.min_boundary_um) || k.boundary_um > 3))
    return reject('Unsupported Femwell TE0 strip cross-section');
  for (const [key, value] of Object.entries(k)) {
    if (!Object.hasOwn(experiment.properties.solver_settings.properties, key) ||
        (key !== 'boundary_condition' && !Number.isFinite(value))) return schema;
  }
  const [lo, hi] = catalog.mesh_accuracy;
  if (k.mesh_accuracy !== undefined && !Number.isInteger(k.mesh_accuracy)) return schema;
  if (k.mesh_accuracy < lo || k.mesh_accuracy > hi) return reject('mesh_accuracy');
  for (const key of ['ppw', 'pml_um', 'boundary_um', 'thermal_margin_um']) {
    if (k[key] < l['min_' + key]) return reject(key);
  }
  if (k.delta_k < 0 || k.delta_k > l.max_delta_k) return reject('thermal safety');
  if (k.mesh_nm !== undefined && (k.mesh_nm <= 0 || k.mesh_nm > l.max_mesh_nm ||
      w && k.mesh_nm * material.n_core_1550 * (k.ppw ?? l.min_ppw) > w.start)) return reject('mesh resolution');
  const seenCanonical = new Set();
  for (const p of s.parameters) {
    if (typeof p?.name !== 'string') return schema;
    const canon = canonicalParam(s.device_pack, p.name);
    if (femwell && !['width', 'height'].includes(canon)) return reject('Femwell requires width or height');
    if (seenCanonical.has(canon)) return schema;
    seenCanonical.add(canon);
    const rule = catalog.packs[s.device_pack]?.[canon];
    for (const row of s.candidates) for (const corner of s.corners) {
      if (s.engine === 'interconnect' && canon === 'heater_power_mw' && (corner.offsets?.[p.name] ?? 0) !== 0)
        return reject('Fixed nominal heater drive cannot have corner offsets');
      const x = row.values?.[p.name] + (corner.offsets?.[p.name] ?? 0);
      if (!Number.isFinite(x)) return schema;
      for (const [key, names] of Object.entries(catalog.geometry)) {
        if (!names.includes(p.name) && !names.includes(canon)) continue;
        const nm = convertUnit(x, p.unit, 'nm');
        if (nm === null) return schema;
        if (nm < Math.max(l[key], l.min_feature_nm)) return reject(key);
      }
      if (rule) {
        const converted = convertUnit(x, p.unit, rule.unit);
        if (femwell && converted > (canon === 'width' ? 1000 : 300)) return reject('Femwell cross-section');
        if (converted === null) return schema;
        if (converted < rule.min || converted > rule.max) return reject('device bounds');
      }
    }
  }
  if (femwell && (!seenCanonical.has('width') && 500 < Math.max(l.min_width_nm, l.min_feature_nm) ||
      !seenCanonical.has('height') && 220 < l.min_feature_nm))
    return reject('Femwell default cross-section violates PDK dimensions');
  for (const g of s.goals_v2) {
    if (typeof g.metric !== 'string') return schema;
    const m = g.metric.toLowerCase(), lower = g.comparator === 'gte', x = g.threshold;
    if (catalog.passive_ratios.includes(m) && (lower ? x > 1 : x < 0) ||
        catalog.loss_db.includes(m) && !lower && x < 0) return reject('passivity');
    if (['neff', 'n_eff'].includes(m) &&
        (lower ? x > material.n_core_1550 : x < material.n_clad_1550)) return reject('guided index');
  }
  return null;
}

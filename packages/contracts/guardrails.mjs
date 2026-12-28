import catalog from './pdk-guardrails.v1.json' with { type: 'json' };
import experiment from './experiment.v2.schema.json' with { type: 'json' };

export function knowledge() {
  return structuredClone(catalog);
}

const schema = { code: 'SCHEMA_ERROR', message: 'Invalid PDK or experiment fields' };
const reject = message => ({ code: 'GUARDRAIL_REJECTED', message });
const scales = new Map([['nm', 1], ['um', 1000], ['µm', 1000], ['m', 1e9]]);

// Shared browser and harness rules. Structural errors are handled by each caller too.
export function preflight(s) {
  const source = s?.project_source;
  if (!source || !Array.isArray(s.parameters) || !Array.isArray(s.candidates) ||
      !Array.isArray(s.corners) || !Array.isArray(s.goals_v2)) return schema;
  const stack = source.stack_id === 'custom' || source.stack_id === undefined ? 'soi_220nm' : source.stack_id;
  if (!Object.hasOwn(catalog.stacks, stack)) return schema;
  const material = catalog.stacks[stack];
  const l = source.pdk === undefined ? catalog.limits : source.pdk;
  if (!l || Object.keys(l).length !== Object.keys(catalog.limits).length) return schema;
  for (const key of Object.keys(catalog.limits)) {
    if (!Object.hasOwn(l, key) || !Number.isFinite(l[key]) || l[key] <= 0) return schema;
  }
  for (const [key, base] of Object.entries(catalog.limits)) {
    if (key.startsWith('min_') ? l[key] < base : l[key] > base) return reject('PDK relaxation');
  }
  const w = s.wavelength_nm;
  if (l.min_wavelength_nm > l.max_wavelength_nm ||
      w && (w.start < l.min_wavelength_nm || w.stop > l.max_wavelength_nm)) return reject('dispersion');
  const k = s.solver_settings ?? {};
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
  for (const p of s.parameters) {
    const rule = catalog.packs[s.device_pack]?.[p.name];
    for (const row of s.candidates) for (const corner of s.corners) {
      const x = row.values?.[p.name] + (corner.offsets?.[p.name] ?? 0);
      if (!Number.isFinite(x)) return schema;
      for (const [key, names] of Object.entries(catalog.geometry)) {
        if (!names.includes(p.name)) continue;
        if (!scales.has(p.unit)) return schema;
        if (x * scales.get(p.unit) < Math.max(l[key], l.min_feature_nm)) return reject(key);
      }
      if (rule && rule.unit === p.unit && (x < rule.min || x > rule.max)) return reject('device bounds');
    }
  }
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

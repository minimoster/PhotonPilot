import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { formatStatusSource } from '../src/App.tsx';
import {
  availablePortPairs,
  buildTwoTierDiagnosis,
  compareCompatibility,
  compareV2Metrics,
  finitePoints,
  numericalObservations,
  paretoScatter,
  sMatrixPeakColumnPower,
  sMatrixSeries,
  spectrumIntegrity,
} from '../src/lab-data.ts';
import type { Run, Spec, SpecV2 } from '../src/types.ts';
import ExperimentCanvas from '../src/components/ExperimentCanvas.tsx';
import PiPanel from '../src/components/PiPanel.tsx';
import SpecReview, { ParentResult } from '../src/components/SpecReview.tsx';
import { CompareDialog } from '../src/components/Dialogs.tsx';

const noop = () => {};

function makeV2Spec(overrides: Partial<SpecV2> = {}): SpecV2 {
  return {
    version: '2.0',
    template: 'universal-lumerical-v2',
    execution_mode: 'demo',
    engine: 'mode_eme',
    device_pack: 'mmi_splitter',
    project_source: { mode: 'parameterized_builder', builder_id: 'mmi_splitter', stack_id: 'soi_220nm' },
    wavelength_nm: { start: 1500, stop: 1600, points: 3 },
    parameters: [{ name: 'mmi_length', target_object: 'mmi_body', property: 'x span', unit: 'um', bounds: [20, 60] }],
    candidates: [{ id: 'c1', values: { mmi_length: 30 } }],
    corners: [{ id: 'nominal', offsets: {} }],
    max_trials: 1,
    goals_v2: [{ id: 'loss', metric: 'IL_max_db', comparator: 'lte', threshold: 3.6, unit: 'dB' }],
    ...overrides,
  };
}

function makeV2Run(id: string, resultOverrides: Record<string, unknown>, specOverrides: Partial<SpecV2> = {}): Run {
  return {
    id,
    project_id: 'prj_1',
    title: `Run ${id}`,
    request: 'Optimize MMI splitter',
    workflow: 'design',
    runtime: 'demo',
    execution_mode: 'demo',
    status: 'completed',
    budget: { max_trials: 12, timeout_seconds: 300 },
    require_review: true,
    created_at: '2026-12-27T00:00:00Z',
    updated_at: '2026-12-27T00:01:00Z',
    spec: makeV2Spec(specOverrides) as unknown as Spec,
    result: {
      schema_version: '2.0',
      provenance: 'analytic-demo',
      validation_status: 'demo_only',
      summary: 'fixture',
      metrics: [],
      spectra: [],
      candidate_results: [
        {
          candidate_id: 'c1',
          corner_id: 'nominal',
          metrics_map: { IL_max_db: 3.3, imbalance_max_db: 0.15 },
          goal_verdicts: { loss: true },
          numeric_passes: true,
          physics_ok: false,
          failed_gates: [],
        },
      ],
      ...resultOverrides,
    } as unknown as Run['result'],
  };
}

test('formatStatusSource handles normal, missing, null, and unknown provenance without throwing', () => {
  assert.equal(formatStatusSource(makeV2Run('r_demo', { provenance: 'analytic-demo' }), 'demo', 'mode_eme'), 'ANALYTIC-DEMO');
  assert.equal(formatStatusSource(makeV2Run('r_lum', { provenance: 'lumerical' }), 'lumerical', 'fdtd'), 'LUMERICAL');
  assert.equal(formatStatusSource(makeV2Run('r_missing', { provenance: undefined }), 'demo', 'mode_eme'), 'UNKNOWN PROVENANCE');
  assert.equal(formatStatusSource(makeV2Run('r_null', { provenance: null }), 'demo', 'mode_eme'), 'UNKNOWN PROVENANCE');
  assert.equal(formatStatusSource(makeV2Run('r_empty', { provenance: '   ' }), 'demo', 'mode_eme'), 'UNKNOWN PROVENANCE');
  assert.equal(formatStatusSource(makeV2Run('r_custom', { provenance: 'legacy-v0' }), 'demo', 'mode_eme'), 'LEGACY-V0');
  assert.equal(formatStatusSource(undefined, 'demo', 'mode_eme'), 'LUMERICAL MODE EME');
  assert.equal(formatStatusSource(undefined, 'demo', undefined), 'DEMO WORKSPACE');
  assert.equal(formatStatusSource(undefined, 'lumerical', undefined), 'LUMERICAL FDTD');
});

test('missing, null, or unknown provenance never mislabels results as Lumerical and renders safely across components', () => {
  for (const rawProv of [undefined, null, '', 'legacy-custom'] as unknown[]) {
    const run = makeV2Run('r_prov', { provenance: rawProv, validation_status: rawProv ? 'needs_review' : undefined });

    const canvasHtml = renderToStaticMarkup(createElement(ExperimentCanvas, {
      run,
      tab: 'spectra',
      selectedWidths: [],
      cornerNm: 0,
      onTabChange: noop,
      onWidthsChange: noop,
      onCornerChange: noop,
      onCompare: noop,
      onIterate: noop,
      onExport: noop,
    }));
    assert.doesNotMatch(canvasHtml, /LUMERICAL · NEEDS REVIEW/);
    if (rawProv === 'legacy-custom') {
      assert.match(canvasHtml, /LEGACY-CUSTOM · NEEDS REVIEW/);
    } else {
      assert.match(canvasHtml, /UNKNOWN PROVENANCE · NEEDS REVIEW/);
    }

    const piHtml = renderToStaticMarkup(createElement(PiPanel, {
      run,
      assets: [],
      runtimes: [{ id: 'demo', name: '离线演示', available: true, detail: 'ok' }],
      workers: [],
      events: [],
      eventsConnected: false,
      eventsFinished: true,
      connected: true,
      busy: false,
      onCreate: async () => {},
      onApprove: async () => {},
      onCancel: noop,
      onIterate: noop,
      onEnvironment: noop,
      onUpload: noop,
      onCommand: noop,
      onClose: noop,
    }));
    assert.doesNotMatch(piHtml, /Lumerical 原生结果/);
    if (rawProv === 'legacy-custom') {
      assert.match(piHtml, /legacy-custom/);
    } else {
      assert.match(piHtml, /来源未记录/);
    }

    const compareHtml = renderToStaticMarkup(createElement(CompareDialog, {
      run: makeV2Run('r_other', {}),
      runs: [makeV2Run('r_other', {}), run],
      onSelect: noop,
      onClose: noop,
    }));
    assert.ok(compareHtml.includes(run.title));
  }
});

test('compareCompatibility refuses delta math when provenance is missing on both runs', () => {
  const a = makeV2Run('r_a', { provenance: undefined });
  const b = makeV2Run('r_b', { provenance: undefined });
  const assessment = compareCompatibility(a, b);
  assert.equal(assessment.compatible, false);
  assert.ok(assessment.reasons.some(r => r.includes('来源')));
});

test('partial v2 result with null/missing subfields (gates, measured, metrics_map, failed_gates, candidate_results, outputs) does not crash selectors or views', () => {
  const partialFde = makeV2Run(
    'r_partial_fde',
    {
      provenance: null,
      validation_status: null,
      solver_telemetry: { status: 'partial', residual: NaN, diverged: null },
      candidate_results: [
        {
          candidate_id: 'c1',
          corner_id: 'nominal',
          metrics_map: { neff: 2.44, te_fraction: null, boundary_tail_fraction: null },
          goal_verdicts: null,
          numeric_passes: false,
          physics_ok: false,
          failed_gates: null,
        },
        {
          candidate_id: 'c2',
          corner_id: 'nominal',
          metrics_map: null,
          goal_verdicts: null,
          numeric_passes: false,
          physics_ok: false,
          failed_gates: null,
        },
      ],
      mode_table: [{ mode_index: 1, neff: 2.44, overlap: null }],
      s_matrix: [{ candidate_id: 'c1', corner_id: 'nominal', wavelength_nm: 1550, port_in: 'p1', outputs: null }],
      evidence_bundle: {
        rubric_version: 'universal-gates-v2',
        verdict: 'inconclusive',
        gates: [{ gate_id: 'mode_or_boundary_integrity', status: 'needs_review', message: 'omitted measured' }],
      },
    },
    { engine: 'mode_fde', device_pack: 'strip_waveguide' },
  );

  // Selectors must not throw
  assert.deepEqual(availablePortPairs(partialFde.result), []);
  assert.deepEqual(sMatrixSeries(partialFde.result, 'c1', 'nominal', 'p1', 'p2'), []);
  assert.equal(sMatrixPeakColumnPower(partialFde.result), 0);
  assert.equal(paretoScatter(partialFde, 'nominal'), null);
  assert.ok(buildTwoTierDiagnosis(partialFde, []));
  assert.ok(Array.isArray(compareV2Metrics(partialFde, makeV2Run('r_ref', {}))));

  // Every canvas tab must render without throwing
  for (const tab of ['spectra', 'geometry', 'fields', 'matrix'] as const) {
    const html = renderToStaticMarkup(createElement(ExperimentCanvas, {
      run: partialFde,
      tab,
      selectedWidths: [],
      cornerNm: 0,
      onTabChange: noop,
      onWidthsChange: noop,
      onCornerChange: noop,
      onCompare: noop,
      onIterate: noop,
      onExport: noop,
    }));
    assert.ok(html.length > 0, tab);
    assert.doesNotMatch(html, /NaN/);
  }

  // Failed/aborted v2 run with schema_version=2.0, omitted candidate_results, and gates: null
  const abortedV2 = makeV2Run('r_aborted', {
    provenance: undefined,
    candidate_results: undefined,
    metrics: null,
    spectra: null,
    evidence_bundle: {
      rubric_version: 'universal-gates-v2',
      verdict: 'rejected',
      gates: null,
    },
  });
  abortedV2.status = 'failed';
  abortedV2.error = 'worker exited early';

  assert.equal(paretoScatter(abortedV2, 'nominal'), null);
  for (const tab of ['spectra', 'geometry', 'fields', 'matrix'] as const) {
    const html = renderToStaticMarkup(createElement(ExperimentCanvas, {
      run: abortedV2,
      tab,
      selectedWidths: [],
      cornerNm: 0,
      onTabChange: noop,
      onWidthsChange: noop,
      onCornerChange: noop,
      onCompare: noop,
      onIterate: noop,
      onExport: noop,
    }));
    assert.ok(html.length > 0, `aborted-${tab}`);
  }
});

test('partial v1 result and parent_evidence with null metrics/points/evidence_bundle render without crashing', () => {
  const v1Run = {
    id: 'r_v1_partial',
    project_id: 'prj_1',
    title: 'V1 partial',
    request: 'MZI sweep',
    workflow: 'improve',
    runtime: 'demo',
    execution_mode: 'demo',
    status: 'completed',
    budget: { max_trials: 3, timeout_seconds: 60 },
    created_at: '2026-12-27T00:00:00Z',
    updated_at: '2026-12-27T00:01:00Z',
    spec: {
      version: '1.0',
      template: 'mzi-width-sweep',
      wavelength_nm: { start: 1500, stop: 1600, points: 3 },
      widths_um: [1.5],
      arm_length_um: 200,
      width_error_nm: 10,
      input_mode: 'TE0',
      metric: 'output_contrast',
      drive_policy: 'fixed_nominal',
      goals: { nominal_er_db: 30, max_delta_er_db: 5, max_il_db: 1 },
      max_trials: 3,
      execution_mode: 'demo',
    },
    result: {
      provenance: null,
      validation_status: null,
      summary: 'legacy',
      metrics: null,
      spectra: [{ width_um: 1.5, corner_nm: 0, points: null }],
      evidence_bundle: {
        rubric_version: 'mzi-gates-v1',
        verdict: 'inconclusive',
        gates: null,
        artifact_sha256: null,
      },
    },
    parent_evidence: {
      run_id: 'r_parent_v1',
      status: 'completed',
      execution_mode: 'demo',
      result: {
        provenance: null,
        validation_status: null,
        metrics: [{ width_um: 1.5, er_min_db: null, er_change_max_db: undefined, il_max_db: NaN, passes: false }],
      },
    },
  } as unknown as Run;

  assert.deepEqual(finitePoints(v1Run.result!.spectra[0]), []);
  assert.equal(spectrumIntegrity(v1Run.result!.spectra[0], v1Run.spec!).valid, false);
  assert.ok(Array.isArray(numericalObservations(v1Run)));

  const parentHtml = renderToStaticMarkup(createElement(ParentResult, { evidence: v1Run.parent_evidence! }));
  assert.match(parentHtml, /来源未记录/);
  assert.doesNotMatch(parentHtml, /NaN/);

  const v2ParentHtml = renderToStaticMarkup(createElement(ParentResult, {
    evidence: {
      run_id: 'r_parent_v2',
      status: 'completed',
      execution_mode: 'demo',
      engine: 'mode_eme',
      device_pack: 'mmi_splitter',
      candidate_results: [
        { candidate_id: 'c1', corner_id: 'nominal', metrics_map: null, goal_verdicts: null, numeric_passes: false, physics_ok: false, failed_gates: null },
      ],
    } as unknown as NonNullable<Run['parent_evidence']>,
  }));
  assert.match(v2ParentHtml, /r_parent_v2/);

  const reviewRun = makeV2Run('r_rev_parent', {});
  reviewRun.status = 'awaiting_review';
  reviewRun.parent_evidence = {
    run_id: 'r_parent_v2',
    status: 'completed',
    execution_mode: 'demo',
    engine: 'mode_eme',
    device_pack: 'mmi_splitter',
    candidate_results: [
      { candidate_id: 'c1', corner_id: 'nominal', metrics_map: null, goal_verdicts: null, numeric_passes: false, physics_ok: false, failed_gates: null },
    ],
  } as unknown as Run['parent_evidence'];
  const reviewHtml = renderToStaticMarkup(createElement(SpecReview, {
    run: reviewRun as Run & { spec: Spec },
    workers: [],
    busy: false,
    connected: true,
    onApprove: async () => {},
  }));
  assert.match(reviewHtml, /确认并执行/);
});

import { useEffect, useId, useMemo, useRef, useState } from 'react';
import type { CSSProperties, KeyboardEvent, PointerEvent as ReactPointerEvent, RefObject } from 'react';
import { Activity, ArrowRight, Check, ChevronDown, CircleDot, Download, FileCode2, Flame, GitBranch, GitCompare, GripHorizontal, Info, Layers3, Network, ScanLine, ShieldAlert, ShieldCheck, Sparkles, Table2, TriangleAlert, Waves } from 'lucide-react';
import type { ArtifactRef, CandidateResult, CandidateTuple, CornerDef, GoalV2, Metric, ModeRow, ParameterDef, PhysicsGate, Run, RunEvent, SMatrixSample, SpecV2, Spectrum } from '../types';
import { asText, ENGINE_META, engineShortLabel, isRecord, isResultV2, isSpecV2, normalizedProvenance, objectItems, recordEntries, STACK_LABELS, stringItems, validGateIds } from '../types';
import type { ComposerSeed } from './PiPanel';
import {
  availableCorners,
  availablePortPairs,
  availableV2Candidates,
  availableV2Corners,
  availableWidths,
  buildTwoTierDiagnosis,
  candidateIntegrity,
  compareCompatibility,
  compareMetrics,
  compareSpec,
  compareV2Metrics,
  finitePoints,
  lossBudgetSegments,
  metricDisplayLabel,
  nearestPoint,
  nearestSMatrixPoint,
  numericalObservations,
  parameterMatrix,
  paretoScatter,
  sameSample,
  sMatrixSeries,
  spectrumColors,
  validSpectraAtCorner,
  worstContrastShift,
} from '../lab-data';
import type { ParetoData, PlotMetric, SMatrixPlotMode, SpectrumField } from '../lab-data';

export type CanvasTab = 'geometry' | 'spectra' | 'fields' | 'matrix';
export interface ExperimentCanvasProps {
  run?: Run;
  compareRun?: Run;
  events?: RunEvent[];
  tab: CanvasTab;
  onTabChange: (tab: CanvasTab) => void;
  selectedWidths: number[];
  onWidthsChange: (widths: number[]) => void;
  cornerNm: number;
  onCornerChange: (corner: number) => void;
  onCompare: () => void;
  onIterate: (request: string, options?: Partial<Omit<ComposerSeed, 'key' | 'request'>>) => void;
  onExport: () => void;
  onDownloadArtifact?: (artifact: ArtifactRef) => void;
  busy?: boolean;
  canCompare?: boolean;
}

const tabs: { id: CanvasTab; name: string; icon: typeof Waves }[] = [
  { id: 'geometry', name: '实验条件', icon: Network },
  { id: 'spectra', name: '光谱对比', icon: Activity },
  { id: 'fields', name: '模式与光场', icon: ScanLine },
  { id: 'matrix', name: '工况矩阵', icon: Table2 },
];
const fmt = (value: number | undefined | null, digits = 2) => value !== undefined && value !== null && Number.isFinite(value) ? value.toFixed(digits) : '—';
const signed = (value: number | undefined | null, digits = 2) => value === undefined || value === null || !Number.isFinite(value) ? '—' : `${value > 0 ? '+' : ''}${value.toFixed(digits)}`;
const cornerLabel = (corner: number) => corner === 0 ? '名义 0 nm' : `${corner > 0 ? '+' : ''}${corner} nm`;
const isChosen = (selected: number[], width: number) => selected.length === 0 || selected.includes(width);
const isChosenStr = (selected: string[], id: string) => selected.length === 0 || selected.includes(id);

function normCoord(value: number, lo: number, hi: number): number {
  const halfSpan = hi / 2 - lo / 2;
  if (!Number.isFinite(halfSpan) || halfSpan <= 1e-12) return 0.5;
  const ratio = (value / 2 - lo / 2) / halfSpan;
  return Number.isFinite(ratio) ? ratio : 0.5;
}

function paretoBounds(values: number[]): { lo: number; hi: number; ticks: [number, number, number] } {
  const min = Math.min(...values), max = Math.max(...values);
  const halfSpan = max / 2 - min / 2;
  const halfPad = Math.max(halfSpan * 0.12, Math.abs(min / 2) * 0.05, 0.025);
  const halfLo = Math.max(-Number.MAX_VALUE / 2, min / 2 - halfPad);
  const halfHi = Math.min(Number.MAX_VALUE / 2, max / 2 + halfPad);
  const lo = halfLo * 2, hi = halfHi * 2;
  return { lo, hi, ticks: [lo, halfLo + halfHi, hi] };
}

function provenancePill(run?: Run): { text: string; tone: 'demo' | 'review' | 'none' } {
  const res = run?.result;
  if (!res) return { text: run ? '等待数据' : 'NO DATA', tone: 'none' };
  const prov = normalizedProvenance(res.provenance);
  if (!prov) return { text: 'UNKNOWN PROVENANCE · NEEDS REVIEW', tone: 'review' };
  if (prov === 'analytic-demo') return { text: 'ANALYTIC-DEMO · DEMO ONLY', tone: 'demo' };
  if (prov === 'compact-physics-l0') return { text: 'COMPACT L0 · DEMO ONLY', tone: 'demo' };
  if (prov === 'open-numerical' || prov === 'l1-fdms-tmm') return { text: 'OPEN-NUMERICAL · NEEDS REVIEW', tone: 'review' };
  if (prov === 'lumerical') return { text: 'LUMERICAL · NEEDS REVIEW', tone: 'review' };
  return { text: `${prov.toUpperCase()} · NEEDS REVIEW`, tone: 'review' };
}

function useBox(ref: RefObject<HTMLDivElement | null>, fallback = { width: 760, height: 360 }, enabled = true) {
  const [box, setBox] = useState(fallback);
  useEffect(() => {
    if (!enabled || !ref.current) return;
    const element = ref.current;
    const update = () => {
      const rect = element.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) setBox({ width: Math.round(rect.width), height: Math.round(rect.height) });
    };
    update();
    const observer = new ResizeObserver(update); observer.observe(element);
    return () => observer.disconnect();
  }, [ref, enabled]);
  return box;
}

export default function ExperimentCanvas(props: ExperimentCanvasProps) {
  const { run, compareRun, events = [], tab, onTabChange, selectedWidths, onWidthsChange, cornerNm, onCornerChange, onCompare, onExport, onIterate, onDownloadArtifact, busy } = props;
  const canvasRef = useRef<HTMLDivElement>(null);
  const { height } = useBox(canvasRef, { width: 760, height: 720 });
  const [metric, setMetric] = useState<PlotMetric>('er');
  const [drawer, setDrawer] = useState<'candidates' | 'comparison' | 'observations'>(compareRun ? 'comparison' : 'candidates');
  const [v2Drawer, setV2Drawer] = useState<'candidates' | 'pareto' | 'diagnosis' | 'comparison'>(compareRun ? 'comparison' : 'candidates');
  const [selectedCandidates, setSelectedCandidates] = useState<string[]>([]);
  const [v2Corner, setV2Corner] = useState<string>('nominal');
  const [drawerHeight, setDrawerHeight] = useState(228);
  const drag = useRef<{ y: number; height: number } | null>(null);
  const maxDrawer = Math.max(150, Math.min(500, height - 300));
  const actualDrawerHeight = Math.min(drawerHeight, maxDrawer);

  const v2 = Boolean(isSpecV2(run?.spec) || isResultV2(run?.result));
  const widths = useMemo(() => availableWidths(run), [run]);
  const corners = useMemo(() => availableCorners(run), [run]);
  const v2Candidates = useMemo(() => availableV2Candidates(run), [run]);
  const v2Corners = useMemo(() => availableV2Corners(run), [run]);
  const activeCorner = corners.includes(cornerNm) ? cornerNm : corners.includes(0) ? 0 : corners[0] ?? cornerNm;
  const activeV2Corner = v2Corners.includes(v2Corner) ? v2Corner : v2Corners[0] ?? 'nominal';
  const comparison = useMemo(() => compareCompatibility(run, compareRun), [run, compareRun]);
  const pill = provenancePill(run);
  const physicallyInvalid = run?.result?.physics_status === 'physically_invalid' || (isRecord(run?.result?.evidence_bundle) && run.result.evidence_bundle.verdict === 'rejected');

  useEffect(() => {
    setDrawer(compareRun ? 'comparison' : 'candidates');
    setV2Drawer(compareRun ? 'comparison' : 'candidates');
  }, [compareRun?.id]);
  useEffect(() => {
    setSelectedCandidates([]);
    setV2Corner('nominal');
  }, [run?.id]);
  useEffect(() => { if (!v2 && corners.length && activeCorner !== cornerNm) onCornerChange(activeCorner); }, [v2, corners.length, activeCorner, cornerNm, onCornerChange]);

  const selectWidth = (width: number, additive = false) => {
    if (!additive) { onWidthsChange(selectedWidths.length === 1 && selectedWidths[0] === width ? [] : [width]); return; }
    const base = selectedWidths.length ? selectedWidths : widths;
    const next = base.includes(width) ? base.filter(w => w !== width) : [...base, width];
    onWidthsChange(next.length === widths.length ? [] : next.length ? next : [width]);
  };
  const selectCandidate = (id: string, additive = false) => {
    if (!additive) { setSelectedCandidates(prev => prev.length === 1 && prev[0] === id ? [] : [id]); return; }
    setSelectedCandidates(prev => {
      const base = prev.length ? prev : v2Candidates;
      const next = base.includes(id) ? base.filter(c => c !== id) : [...base, id];
      return next.length === v2Candidates.length ? [] : next.length ? next : [id];
    });
  };

  const resize = (value: number) => setDrawerHeight(Math.max(150, Math.min(maxDrawer, value)));
  const resizeKey = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowUp') resize(actualDrawerHeight + (event.shiftKey ? 48 : 16));
    else if (event.key === 'ArrowDown') resize(actualDrawerHeight - (event.shiftKey ? 48 : 16));
    else if (event.key === 'Home') resize(150);
    else if (event.key === 'End') resize(maxDrawer);
    else return;
    event.preventDefault();
  };
  const compare = () => { onTabChange('spectra'); onCompare(); };

  const headerTitle = useMemo(() => {
    if (!v2) {
      return tab === 'spectra' ? `宽度与容差 / ${metric === 'er' ? 'ER' : metric === 'il' ? 'IL' : 'P₃ · P₄'}` : tabs.find(t => t.id === tab)?.name;
    }
    const spec = run?.spec as SpecV2 | undefined;
    const engineLabel = spec ? engineShortLabel(spec.engine) : 'Universal v2';
    if (tab === 'spectra') {
      if (spec?.engine === 'heat') return `${engineLabel} · 热光权衡与安全`;
      if (spec?.engine === 'mode_fde' && !run?.result?.s_matrix?.length) return `${engineLabel} · 模式色散与损耗`;
      if (spec?.engine === 'interconnect') return `${engineLabel} · 光子电路与 S 矩阵`;
      return `${engineLabel} · S 矩阵与损耗预算`;
    }
    if (tab === 'fields') return `${engineLabel} · 模式 / 热光 / 电路`;
    if (tab === 'geometry') return `${engineLabel} · 规范与上游产物`;
    return `${engineLabel} · 候选角点矩阵`;
  }, [v2, tab, metric, run?.spec, run?.result?.s_matrix?.length]);

  const diagnosis = useMemo(() => (v2 ? buildTwoTierDiagnosis(run, events) : null), [v2, run, events]);

  return <div className="experiment-canvas" ref={canvasRef}>
    <div className="ec-panel" id="lab-canvas-panel" role="tabpanel" aria-labelledby={`lab-view-${tab}`}>
      <header className="ec-view-header">
        <div className="ec-view-title">
          <h2>{headerTitle}</h2>
          <span className="ec-run-label" title={asText(run?.title)}>{run ? asText(run.title) : '尚未选择实验'}</span>
        </div>
        <div className="ec-view-actions">
          {physicallyInvalid && <span className="ec-badge-invalid" title="物理门禁否决，原始曲线保留供排错"><ShieldAlert size={12} />PHYSICALLY INVALID</span>}
          <span className={`ec-provenance ${pill.tone === 'review' ? 'native' : pill.tone === 'demo' ? 'demo' : ''}`}>{pill.text}</span>
          <button type="button" className="ec-icon-button" title="选择运行对照" aria-label="选择运行对照" onClick={compare} disabled={!run || busy || props.canCompare === false}><GitCompare size={16} /></button>
          <button type="button" className="ec-icon-button" title="导出当前运行记录" aria-label="导出当前运行记录" onClick={onExport} disabled={!run || busy}><Download size={16} /></button>
        </div>
      </header>

      {v2 ? (
        tab === 'spectra' ? <div className="ec-spectrum-workspace">
          <V2PrimaryView
            run={run!}
            selectedCandidates={selectedCandidates}
            onSelectCandidate={selectCandidate}
            onClearCandidates={() => setSelectedCandidates([])}
            cornerId={activeV2Corner}
            corners={v2Corners}
            onCornerChange={setV2Corner}
            onOpenDiagnosis={() => setV2Drawer('diagnosis')}
          />
          <section className="ec-data-drawer" style={{ height: actualDrawerHeight } as CSSProperties} aria-label="v2 实验数据抽屉">
            <div className="ec-drawer-resizer" role="separator" aria-label="调整数据抽屉高度，使用上下方向键" aria-orientation="horizontal" aria-valuemin={150} aria-valuemax={maxDrawer} aria-valuenow={Math.round(actualDrawerHeight)} tabIndex={0} onKeyDown={resizeKey}
              onPointerDown={event => { if (event.button !== 0) return; event.preventDefault(); drag.current = { y: event.clientY, height: actualDrawerHeight }; event.currentTarget.setPointerCapture(event.pointerId); }}
              onPointerMove={event => { if (drag.current) resize(drag.current.height + drag.current.y - event.clientY); }}
              onPointerUp={event => { drag.current = null; if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId); }} onPointerCancel={() => { drag.current = null; }}>
              <GripHorizontal size={18} /><span>拖动调整 · ↑ ↓</span>
            </div>
            <div className="ec-drawer-tabs">
              <div role="tablist" aria-label="v2 数据抽屉内容">
                <button type="button" role="tab" aria-selected={v2Drawer === 'candidates'} className={v2Drawer === 'candidates' ? 'active' : ''} onClick={() => setV2Drawer('candidates')}>
                  候选结果 <span>{objectItems<CandidateResult>(run?.result?.candidate_results).length}</span>
                </button>
                <button type="button" role="tab" aria-selected={v2Drawer === 'pareto'} className={v2Drawer === 'pareto' ? 'active' : ''} onClick={() => setV2Drawer('pareto')}>
                  Pareto 权衡
                </button>
                <button type="button" role="tab" aria-selected={v2Drawer === 'diagnosis'} className={v2Drawer === 'diagnosis' ? 'active' : ''} onClick={() => setV2Drawer('diagnosis')}>
                  诊断与产物 {diagnosis && <span className={diagnosis.tier1.status === 'fail' ? 'warning' : ''}>{diagnosis.tier1.status === 'fail' ? '否决' : diagnosis.tier1.status === 'pass' ? '通过' : '待复核'}</span>}
                </button>
                <button type="button" role="tab" aria-selected={v2Drawer === 'comparison'} className={v2Drawer === 'comparison' ? 'active' : ''} onClick={() => compareRun ? setV2Drawer('comparison') : compare()} disabled={!run || props.canCompare === false}>
                  运行对照 {compareRun && <span className={!comparison.compatible ? 'warning' : ''}>{comparison.compatible ? 'DIFF' : '参考'}</span>}
                </button>
              </div>
              <span className="ec-drawer-hint">
                {v2Drawer === 'candidates' ? '点击行聚焦曲线 · Shift 多选' : v2Drawer === 'pareto' ? '物理无效点永不计入 Pareto 前沿' : v2Drawer === 'diagnosis' ? 'Tier-1 仿真有效性优先于 Tier-2 物理归因' : '跨引擎/不同网格不计算差值'}
              </span>
            </div>
            <div className="ec-drawer-content">
              {v2Drawer === 'candidates' && <V2CandidateTable run={run!} cornerId={activeV2Corner} selectedCandidates={selectedCandidates} onSelectCandidate={selectCandidate} />}
              {v2Drawer === 'pareto' && <V2ParetoPanel run={run!} cornerId={activeV2Corner} selectedCandidates={selectedCandidates} onSelectCandidate={selectCandidate} />}
              {v2Drawer === 'diagnosis' && <V2DiagnosisCard run={run!} events={events} onIterate={onIterate} onDownloadArtifact={onDownloadArtifact} busy={busy} />}
              {v2Drawer === 'comparison' && <V2RunComparison run={run!} baseline={compareRun} onCompare={onCompare} />}
            </div>
          </section>
        </div> : tab === 'geometry' ? (
          <V2GeometryView run={run!} onSpectra={() => onTabChange('spectra')} onExport={onExport} busy={busy} />
        ) : tab === 'fields' ? (
          <V2ModalDetailsView run={run!} cornerId={activeV2Corner} onSpectra={() => onTabChange('spectra')} onExport={onExport} busy={busy} />
        ) : (
          <V2MatrixView run={run!} selectedCandidates={selectedCandidates} onInspect={(cid, kid) => { setSelectedCandidates([cid]); setV2Corner(kid); onTabChange('spectra'); }} />
        )
      ) : (
        tab === 'spectra' ? <div className="ec-spectrum-workspace">
          <SpectraView run={run} compareRun={compareRun} selectedWidths={selectedWidths} onSelectWidth={selectWidth} onWidthsChange={onWidthsChange} corner={activeCorner} corners={corners} onCornerChange={onCornerChange} metric={metric} onMetricChange={setMetric} />
          <section className="ec-data-drawer" style={{ height: actualDrawerHeight } as CSSProperties} aria-label="实验数据抽屉">
            <div className="ec-drawer-resizer" role="separator" aria-label="调整数据抽屉高度，使用上下方向键" aria-orientation="horizontal" aria-valuemin={150} aria-valuemax={maxDrawer} aria-valuenow={Math.round(actualDrawerHeight)} tabIndex={0} onKeyDown={resizeKey}
              onPointerDown={event => { if (event.button !== 0) return; event.preventDefault(); drag.current = { y: event.clientY, height: actualDrawerHeight }; event.currentTarget.setPointerCapture(event.pointerId); }}
              onPointerMove={event => { if (drag.current) resize(drag.current.height + drag.current.y - event.clientY); }}
              onPointerUp={event => { drag.current = null; if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId); }} onPointerCancel={() => { drag.current = null; }}><GripHorizontal size={18} /><span>拖动调整 · ↑ ↓</span></div>
            <div className="ec-drawer-tabs"><div role="tablist" aria-label="数据抽屉内容"><button type="button" role="tab" aria-selected={drawer === 'candidates'} className={drawer === 'candidates' ? 'active' : ''} onClick={() => setDrawer('candidates')}>候选参数 <span>{objectItems<Metric>(run?.result?.metrics).length}</span></button><button type="button" role="tab" aria-selected={drawer === 'comparison'} className={drawer === 'comparison' ? 'active' : ''} onClick={() => compareRun ? setDrawer('comparison') : compare()} disabled={!run || props.canCompare === false}>运行对照 {compareRun && <span className={!comparison.compatible ? 'warning' : ''}>{comparison.compatible ? 'DIFF' : '参考'}</span>}</button><button type="button" role="tab" aria-selected={drawer === 'observations'} className={drawer === 'observations' ? 'active' : ''} onClick={() => setDrawer('observations')}>数值观察</button></div><span className="ec-drawer-hint">{drawer === 'candidates' ? '点击行聚焦曲线 · Shift 多选' : drawer === 'comparison' ? '差值 = 当前 − 基线' : '建议只预填，运行前仍需确认'}</span></div>
            <div className="ec-drawer-content">
              {drawer === 'candidates' && <CandidateTable run={run} selectedWidths={selectedWidths} onSelectWidth={selectWidth} widths={widths} />}
              {drawer === 'comparison' && <RunComparison run={run} baseline={compareRun} onCompare={onCompare} />}
              {drawer === 'observations' && <Observations run={run} selectedWidths={selectedWidths} onIterate={onIterate} busy={busy} />}
            </div>
          </section>
        </div> : tab === 'geometry' ? <GeometryView run={run} onSpectra={() => onTabChange('spectra')} onExport={onExport} busy={busy} /> : tab === 'fields' ? <FieldsView run={run} onSpectra={() => onTabChange('spectra')} onExport={onExport} busy={busy} /> : <MatrixView run={run} selectedWidths={selectedWidths} onInspect={(width, corner) => { onWidthsChange([width]); onCornerChange(corner); onTabChange('spectra'); }} />
      )}
    </div>
  </div>;
}

// ============================================================================
// Spec v2.0 / Result v2.0 Multi-Modal Scientific Views
// ============================================================================

function V2PrimaryView({ run, selectedCandidates, onSelectCandidate, onClearCandidates, cornerId, corners, onCornerChange, onOpenDiagnosis }: {
  run: Run;
  selectedCandidates: string[];
  onSelectCandidate: (id: string, additive?: boolean) => void;
  onClearCandidates: () => void;
  cornerId: string;
  corners: string[];
  onCornerChange: (corner: string) => void;
  onOpenDiagnosis: () => void;
}) {
  const spec = run.spec as SpecV2 | undefined;
  const result = run.result;
  const hasSMatrix = objectItems<SMatrixSample>(result?.s_matrix).length > 0;
  const failedGates = objectItems<PhysicsGate>(isRecord(result?.evidence_bundle) ? result.evidence_bundle.gates : undefined).filter(g => g.status === 'fail');
  const warningBanner = (result?.physics_status === 'physically_invalid' || failedGates.length > 0) && (
    <div className="ec-integrity-warning ec-v2-gate-banner" role="alert">
      <TriangleAlert size={14} />
      <span>物理门禁否决（{failedGates.map(g => asText(g.gate_id)).filter(Boolean).join('、') || asText(result?.physics_status)}）：原始曲线与数据完整保留供排错，所有候选不计入达标。</span>
      <button type="button" className="ec-text-button" onClick={onOpenDiagnosis}>查看两级诊断 <ArrowRight size={12} /></button>
    </div>
  );

  if (!result) {
    return <section className="ec-chart-section">
      <EmptyData
        icon={spec?.engine === 'heat' ? Flame : Waves}
        title={run.status === 'failed' ? '本次 v2 运行未返回结果' : `等待 ${spec ? engineShortLabel(spec.engine) : 'v2'} 仿真结果`}
        detail={asText(run.error) || '这里只显示执行器返回的持久化结果，不填充示意曲线、收敛图或伪造光场。审核并执行后结果会自动刷新。'}
      />
    </section>;
  }

  if (hasSMatrix) {
    return <V2SMatrixView
      run={run}
      selectedCandidates={selectedCandidates}
      onSelectCandidate={onSelectCandidate}
      onClearCandidates={onClearCandidates}
      cornerId={cornerId}
      corners={corners}
      onCornerChange={onCornerChange}
      warningBanner={warningBanner}
    />;
  }

  if (spec?.engine === 'heat' || isRecord(result.thermal_summary)) {
    return <section className="ec-chart-section ec-v2-scroll-section">
      {warningBanner}
      <V2ThermalView run={run} cornerId={cornerId} corners={corners} onCornerChange={onCornerChange} selectedCandidates={selectedCandidates} onSelectCandidate={onSelectCandidate} />
    </section>;
  }

  if (spec?.engine === 'mode_fde' || objectItems<ModeRow>(result.mode_table).length > 0) {
    return <section className="ec-chart-section ec-v2-scroll-section">
      {warningBanner}
      <V2ModeDispersionView run={run} cornerId={cornerId} corners={corners} onCornerChange={onCornerChange} />
    </section>;
  }

  return <section className="ec-chart-section ec-v2-scroll-section">
    {warningBanner}
    <V2CircuitSummaryStrip run={run} cornerId={cornerId} />
    <EmptyData icon={Activity} title="已返回候选指标（无 S 矩阵曲线）" detail="请在下方候选结果表、Pareto 权衡与两级诊断卡中查看本次试验的持久化数值指标。" />
  </section>;
}

function V2SMatrixView({ run, selectedCandidates, onSelectCandidate, onClearCandidates, cornerId, corners, onCornerChange, warningBanner }: {
  run: Run;
  selectedCandidates: string[];
  onSelectCandidate: (id: string, additive?: boolean) => void;
  onClearCandidates: () => void;
  cornerId: string;
  corners: string[];
  onCornerChange: (corner: string) => void;
  warningBanner: React.ReactNode;
}) {
  const plotRef = useRef<HTMLDivElement>(null);
  const clipId = `ec-v2clip-${useId().replace(/:/g, '')}`;
  const pairs = useMemo(() => availablePortPairs(run.result), [run.result]);
  const [pairKey, setPairKey] = useState<string>('');
  const [plotMode, setPlotMode] = useState<SMatrixPlotMode>('db');
  const [cursor, setCursor] = useState<{ runId: string; wavelength: number } | null>(null);

  const activePair = pairs.find(p => `${p.port_in}->${p.port_out}` === pairKey) ?? pairs[0];
  const candidates = useMemo(() => availableV2Candidates(run), [run]);
  const box = useBox(plotRef, { width: 760, height: 320 }, Boolean(activePair));

  const seriesList = useMemo(() => {
    if (!activePair || !run.result) return [];
    return candidates.map((cid, index) => ({
      candidateId: cid,
      color: spectrumColors[index % spectrumColors.length],
      points: sMatrixSeries(run.result, cid, cornerId, activePair.port_in, activePair.port_out),
    })).filter(s => s.points.length > 0);
  }, [run.result, candidates, cornerId, activePair]);

  const primary = (selectedCandidates.length ? seriesList.find(s => selectedCandidates.includes(s.candidateId)) : seriesList[0]) ?? seriesList[0];
  const primaryPoints = primary?.points ?? [];
  const allPoints = seriesList.flatMap(s => s.points);
  const lowX = allPoints.length ? Math.min(...allPoints.map(p => p.wavelength_nm)) : 1500;
  const highX = allPoints.length ? Math.max(...allPoints.map(p => p.wavelength_nm)) : 1600;
  const desiredWl = cursor && cursor.runId === run.id ? cursor.wavelength : (lowX / 2 + highX / 2);
  const readout = nearestSMatrixPoint(primaryPoints, Math.max(lowX, Math.min(highX, desiredWl)));

  const yValue = (p: (typeof primaryPoints)[number]): number | null => {
    if (plotMode === 'db') return p.mag_db;
    if (plotMode === 'linear') return p.power;
    if (plotMode === 'phase') return p.unwrapped_phase_rad;
    return p.group_delay_ps;
  };

  const scale = useMemo(() => {
    const values = seriesList.flatMap(s => s.points.map(yValue)).filter((v): v is number => v !== null && Number.isFinite(v));
    if (!values.length) return { low: 0, high: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
    const min = plotMode === 'linear' ? Math.min(0, ...values) : Math.min(...values);
    const max = plotMode === 'linear' ? Math.max(1, ...values) : Math.max(...values);
    const span = Math.max(max - min, plotMode === 'linear' ? 0.05 : 0.2);
    if (!Number.isFinite(span)) {
      const b = paretoBounds(values);
      return { low: plotMode === 'linear' ? Math.max(0, b.lo) : b.lo, high: b.hi, ticks: b.ticks };
    }
    const padding = span * 0.08;
    const rough = (span + 2 * padding) / 4;
    const mag = 10 ** Math.floor(Math.log10(rough));
    const step = ([1, 2, 2.5, 5, 10].find(n => n >= rough / mag) ?? 10) * mag;
    const low = plotMode === 'linear' ? 0 : Math.floor((min - padding) / step) * step;
    const high = Math.ceil((max + padding) / step) * step;
    if (!Number.isFinite(low) || !Number.isFinite(high)) {
      const b = paretoBounds(values);
      return { low: plotMode === 'linear' ? Math.max(0, b.lo) : b.lo, high: b.hi, ticks: b.ticks };
    }
    const count = Math.min(12, Math.max(2, Math.round((high - low) / step) + 1));
    return { low, high, ticks: Array.from({ length: count }, (_, i) => low + (high - low) * i / (count - 1)) };
  }, [seriesList, plotMode]);

  const plotWidth = Math.max(box.width, 280), plotHeight = Math.max(box.height, 180);
  const tickLabels = scale.ticks.map(value => fmt(value, plotMode === 'linear' ? 2 : 1));
  // The 58px gutter fits four monospace characters. Reserve space for longer reflection labels.
  const extraChars = Math.max(4, ...tickLabels.map(label => label.length)) - 4;
  const left = 58 + 7 * extraChars, right = 18, top = 16, bottom = 40;
  const innerWidth = plotWidth - left - right, innerHeight = plotHeight - top - bottom;
  const x = (wl: number) => left + normCoord(wl, lowX, highX) * innerWidth;
  const y = (v: number) => top + (1 - normCoord(v, scale.low, scale.high)) * innerHeight;
  const xTickCount = plotWidth < 450 ? 4 : 6;
  const xTicks = Array.from({ length: xTickCount }, (_, i) => {
    const t = i / Math.max(1, xTickCount - 1);
    return lowX * (1 - t) + highX * t;
  });

  const cursorFromPointer = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (!primaryPoints.length) return;
    const screen = event.currentTarget.getScreenCTM?.();
    if (!screen || innerWidth <= 0) return;
    const { x: px } = new DOMPoint(event.clientX, event.clientY).matrixTransform(screen.inverse());
    // Allow subpixel rounding at the two SVG boundaries. Singular inverses yield NaN.
    if (!Number.isFinite(px) || px < left - 1e-4 || px > plotWidth - right + 1e-4) return;
    const t = Math.max(0, Math.min(1, (px - left) / innerWidth));
    const pt = nearestSMatrixPoint(primaryPoints, lowX * (1 - t) + highX * t);
    if (pt) setCursor({ runId: run.id, wavelength: pt.wavelength_nm });
  };

  const selectedRow = objectItems<CandidateResult>(run.result?.candidate_results).find(r => r.candidate_id === primary?.candidateId && r.corner_id === cornerId);
  const lossSegments = useMemo(() => lossBudgetSegments(selectedRow), [selectedRow]);
  const selectedIndex = readout ? primaryPoints.findIndex(p => p.wavelength_nm === readout.wavelength_nm) : 0;
  const yAxisTitle = plotMode === 'db' ? '|Sij|² (dB)' : plotMode === 'linear' ? '|Sij|²' : plotMode === 'phase' ? '∠Sij (rad)' : 'τg (ps)';

  return <section className="ec-chart-section" aria-label="S 矩阵与损耗预算视图">
    <div className="ec-chart-controls">
      <div className="ec-metric-switch" aria-label="S 参数显示模式">
        {([['db', '|S|² dB'], ['linear', '线性功率'], ['phase', '相位'], ['group_delay', '群延时']] as const).map(([id, label]) => (
          <button type="button" key={id} className={plotMode === id ? 'active' : ''} aria-pressed={plotMode === id} onClick={() => setPlotMode(id)}>{label}</button>
        ))}
      </div>
      {pairs.length > 0 && <label className="ec-port-select">
        <span>端口对</span>
        <select aria-label="选择 S 矩阵端口对" value={activePair ? `${activePair.port_in}->${activePair.port_out}` : ''} onChange={e => setPairKey(e.target.value)}>
          {pairs.map(p => <option key={`${p.port_in}->${p.port_out}`} value={`${p.port_in}->${p.port_out}`}>{p.label}</option>)}
        </select>
        <ChevronDown size={11} />
      </label>}
      <div className="ec-corner-switch" aria-label="工艺角点">
        {corners.map(c => <button type="button" key={c} className={cornerId === c ? 'active' : ''} aria-pressed={cornerId === c} onClick={() => onCornerChange(c)}>{c}</button>)}
      </div>
    </div>
    {warningBanner}
    <V2CircuitSummaryStrip run={run} cornerId={cornerId} compact />
    {seriesList.length > 0 ? <>
      <div className="ec-legend" aria-label="选择聚焦候选">
        {seriesList.map(s => <button type="button" key={s.candidateId} className={!isChosenStr(selectedCandidates, s.candidateId) ? 'muted' : ''} aria-pressed={isChosenStr(selectedCandidates, s.candidateId)} onClick={e => onSelectCandidate(s.candidateId, e.shiftKey || e.ctrlKey || e.metaKey)}>
          <i style={{ background: s.color }} /><span>{s.candidateId}</span>
        </button>)}
        {selectedCandidates.length > 0 && <button type="button" className="ec-reset-selection" onClick={onClearCandidates}>显示全部</button>}
      </div>
      <div className="ec-plot" ref={plotRef}>
        <svg viewBox={`0 0 ${plotWidth} ${plotHeight}`} role="img" aria-label={`S 矩阵 ${activePair?.label} ${yAxisTitle} 光谱`} onPointerMove={cursorFromPointer}>
          <defs><clipPath id={clipId}><rect x={left} y={top} width={innerWidth} height={innerHeight} /></clipPath></defs>
          {scale.ticks.map((val, idx) => <g key={idx}>
            <line className="ec-grid-line" x1={left} x2={plotWidth - right} y1={y(val)} y2={y(val)} />
            <text className="ec-axis-label" x={left - 8} y={y(val) + 4} textAnchor="end">{tickLabels[idx]}</text>
          </g>)}
          {xTicks.map((val, idx) => <g key={idx}>
            <line className="ec-grid-line vertical" x1={x(val)} x2={x(val)} y1={top} y2={plotHeight - bottom} />
            <text className="ec-axis-label" x={x(val)} y={plotHeight - bottom + 20} textAnchor="middle">{fmt(val, highX - lowX < 10 ? 1 : 0)}</text>
          </g>)}
          <rect className="ec-axis-border" x={left} y={top} width={innerWidth} height={innerHeight} />
          <g clipPath={`url(#${clipId})`}>
            {seriesList.map(s => {
              const pts = s.points.map(p => ({ p, v: yValue(p) })).filter((item): item is { p: (typeof s.points)[number]; v: number } => item.v !== null && Number.isFinite(item.v));
              if (!pts.length) return null;
              const chosen = isChosenStr(selectedCandidates, s.candidateId);
              if (pts.length === 1) {
                return <circle key={s.candidateId} cx={x(pts[0].p.wavelength_nm)} cy={y(pts[0].v)} r={4} fill={s.color} opacity={chosen ? 1 : 0.25} />;
              }
              const d = pts.map((item, idx) => `${idx ? 'L' : 'M'}${x(item.p.wavelength_nm).toFixed(2)},${y(item.v).toFixed(2)}`).join(' ');
              return <path key={s.candidateId} d={d} fill="none" stroke={s.color} strokeWidth={chosen ? 2.2 : 1.5} opacity={chosen ? 1 : 0.22} strokeLinejoin="round" strokeLinecap="round" />;
            })}
            {readout && <line className="ec-cursor-line" x1={x(readout.wavelength_nm)} x2={x(readout.wavelength_nm)} y1={top} y2={plotHeight - bottom} />}
            {readout && seriesList.filter(s => isChosenStr(selectedCandidates, s.candidateId)).map(s => {
              const pt = nearestSMatrixPoint(s.points, readout.wavelength_nm);
              const val = pt ? yValue(pt) : null;
              return pt && val !== null ? <circle key={`dot-${s.candidateId}`} cx={x(pt.wavelength_nm)} cy={y(val)} r={3.2} stroke={s.color} className="ec-sample-dot" strokeWidth={1.7} /> : null;
            })}
          </g>
          <text className="ec-axis-title" x={15} y={top + innerHeight / 2} textAnchor="middle" transform={`rotate(-90 15 ${top + innerHeight / 2})`}>{yAxisTitle}</text>
          <text className="ec-axis-title" x={left + innerWidth / 2} y={plotHeight - 3} textAnchor="middle">λ (nm)</text>
        </svg>
      </div>
      <div className="ec-readout" aria-label="S 矩阵采样点精确读数">
        <label>
          <span>候选</span>
          <select aria-label="选择读数候选" value={primary?.candidateId ?? ''} onChange={e => onSelectCandidate(e.target.value)}>
            {seriesList.map(s => <option key={s.candidateId} value={s.candidateId}>{s.candidateId}</option>)}
          </select>
          <ChevronDown size={12} />
        </label>
        <span className="ec-readout-corner">{cornerId} · {activePair?.label}</span>
        <strong>λ = {fmt(readout?.wavelength_nm, 2)} <small>nm</small></strong>
        <span>|S|² = <b>{fmt(readout?.mag_db, 2)} <small>dB</small></b></span>
        <span>线性 <b>{fmt(readout?.power, 5)}</b></span>
        <span>∠S <b>{fmt(readout?.unwrapped_phase_rad, 3)} <small>rad</small></b></span>
        <span>τg <b>{fmt(readout?.group_delay_ps, 3)} <small>ps</small></b></span>
      </div>
      <div className="ec-scrubber">
        <span>{fmt(primaryPoints[0]?.wavelength_nm, 0)}</span>
        <input type="range" aria-label="v2 波长游标" disabled={primaryPoints.length < 2} min={0} max={Math.max(0, primaryPoints.length - 1)} step={1} value={Math.max(0, selectedIndex)} onChange={e => { const pt = primaryPoints[Number(e.target.value)]; if (pt) setCursor({ runId: run.id, wavelength: pt.wavelength_nm }); }} />
        <span>{fmt(primaryPoints.at(-1)?.wavelength_nm, 0)} nm</span>
        <span className="ec-sample-note">实际采样 · {primaryPoints.length} 点</span>
      </div>
      {lossSegments.length > 0 && <div className="ec-loss-budget" aria-label="能量损耗预算分解">
        <div className="ec-loss-header">
          <strong>损耗预算分解 ({primary?.candidateId} · {cornerId})</strong>
          <span>{lossSegments.map(s => `${s.label} ${s.percent.toFixed(1)}%`).join(' · ')}</span>
        </div>
        <div className="ec-loss-bar">
          {lossSegments.map(seg => <div key={seg.key} style={{ width: `${Math.max(0, Math.min(100, seg.percent))}%`, background: seg.color }} title={`${seg.label}: ${seg.percent.toFixed(2)}%`} />)}
        </div>
      </div>}
    </> : <EmptyData icon={Waves} title="该角点暂无 S 矩阵采样" detail="请切换工艺角点或端口对查看其他已返回数据。" />}
  </section>;
}

function V2ModeDispersionView({ run, cornerId, corners, onCornerChange }: { run: Run; cornerId: string; corners: string[]; onCornerChange: (c: string) => void }) {
  const rows = objectItems<CandidateResult>(run.result?.candidate_results).filter(r => r.corner_id === cornerId);
  const modeTable = objectItems<ModeRow>(run.result?.mode_table);
  const primary = rows[0];
  const m = recordEntries<number>(primary?.metrics_map);
  return <div className="ec-v2-card-stack">
    <div className="ec-chart-controls">
      <div className="ec-corner-switch" aria-label="工艺角点">
        {corners.map(c => <button type="button" key={c} className={cornerId === c ? 'active' : ''} onClick={() => onCornerChange(c)}>{c}</button>)}
      </div>
      <span className="ec-chart-definition">MODE FDE 截面本征模 · 仅展示持久化标量与模式表（不含 2D E/H 场图）</span>
    </div>
    {primary && <div className="ec-kpi-grid">
      <div className="ec-kpi"><span>有效折射率 n_eff</span><strong>{fmt(m.neff ?? m.neff_real, 4)}</strong></div>
      <div className="ec-kpi"><span>群折射率 n_g</span><strong>{fmt(m.ng, 4)}</strong></div>
      <div className="ec-kpi"><span>TE 偏振纯度</span><strong>{typeof m.te_fraction === 'number' && Number.isFinite(m.te_fraction) ? `${(m.te_fraction * 100).toFixed(1)} %` : '—'}</strong></div>
      <div className="ec-kpi"><span>传输损耗</span><strong>{fmt(m.loss_db_cm, 3)} <small>dB/cm</small></strong></div>
      <div className="ec-kpi"><span>弯曲损耗</span><strong>{fmt(m.bend_loss_db, 4)} <small>dB</small></strong></div>
      <div className="ec-kpi"><span>有效模场面积</span><strong>{fmt(m.mode_area_um2, 4)} <small>μm²</small></strong></div>
    </div>}
    {rows.length > 0 && <div className="ec-v2-subcard">
      <h3>候选色散与损耗对比 ({cornerId})</h3>
      <div className="ec-table-wrap"><table className="ec-data-table">
        <thead><tr><th>候选</th><th>n_eff</th><th>n_g</th><th>TE 纯度 %</th><th>损耗 (dB/cm)</th><th>弯曲损耗 (dB)</th><th>边界截断</th></tr></thead>
        <tbody>{rows.map((r, idx) => {
          const rm = recordEntries<number>(r.metrics_map);
          const candId = asText(r.candidate_id, '—');
          return <tr key={asText(r.candidate_id) || idx}>
            <td><strong>{candId}</strong></td>
            <td>{fmt(rm.neff ?? rm.neff_real, 4)}</td>
            <td>{fmt(rm.ng, 4)}</td>
            <td>{typeof rm.te_fraction === 'number' && Number.isFinite(rm.te_fraction) ? `${(rm.te_fraction * 100).toFixed(1)}%` : '—'}</td>
            <td>{fmt(rm.loss_db_cm, 3)}</td>
            <td>{fmt(rm.bend_loss_db, 4)}</td>
            <td>{typeof rm.boundary_tail_fraction === 'number' && Number.isFinite(rm.boundary_tail_fraction) ? rm.boundary_tail_fraction.toExponential(2) : '—'}</td>
          </tr>;
        })}</tbody>
      </table></div>
    </div>}
    {modeTable.length > 0 && <div className="ec-v2-subcard">
      <h3>本征模列表 (mode_table)</h3>
      <div className="ec-table-wrap"><table className="ec-data-table">
        <thead><tr><th>模式编号 (1-based)</th><th>有效折射率 n_eff</th><th>模式重叠度 (overlap)</th></tr></thead>
        <tbody>{modeTable.map((row, idx) => <tr key={typeof row.mode_index === 'number' ? row.mode_index : idx}>
          <td><strong>Mode #{fmt(row.mode_index, 0)}</strong></td>
          <td>{fmt(row.neff, 6)}</td>
          <td>{typeof row.overlap === 'number' && Number.isFinite(row.overlap) ? `${(row.overlap * 100).toFixed(2)}%` : '—'}</td>
        </tr>)}</tbody>
      </table></div>
    </div>}
  </div>;
}

function V2ThermalView({ run, cornerId, corners, onCornerChange, selectedCandidates, onSelectCandidate }: {
  run: Run;
  cornerId: string;
  corners: string[];
  onCornerChange: (c: string) => void;
  selectedCandidates: string[];
  onSelectCandidate: (id: string, additive?: boolean) => void;
}) {
  const ts = isRecord(run.result?.thermal_summary) ? run.result.thermal_summary : undefined;
  const rows = objectItems<CandidateResult>(run.result?.candidate_results).filter(r => r.corner_id === cornerId);
  const first = recordEntries<number>(rows[0]?.metrics_map);
  const hotWarning = (ts && Number.isFinite(ts.max_k) && ts.max_k > 750) || rows.some(r => {
    const maxT = recordEntries<number>(r.metrics_map).max_t_heater_k;
    return typeof maxT === 'number' && Number.isFinite(maxT) && maxT > 750;
  });
  return <div className="ec-v2-card-stack">
    <div className="ec-chart-controls">
      <div className="ec-corner-switch" aria-label="工艺角点">
        {corners.map(c => <button type="button" key={c} className={cornerId === c ? 'active' : ''} onClick={() => onCornerChange(c)}>{c}</button>)}
      </div>
      <span className="ec-chart-definition">HEAT 稳态热光分析 · 安全上限 750 K</span>
    </div>
    <div className="ec-kpi-grid">
      <div className="ec-kpi"><span>最低温度 T_min</span><strong>{fmt(ts?.min_k, 1)} <small>K</small></strong></div>
      <div className={`ec-kpi ${hotWarning ? 'warn' : ''}`}><span>最高加热温度 T_max</span><strong>{fmt(ts?.max_k ?? first.max_t_heater_k, 1)} <small>K</small></strong></div>
      <div className="ec-kpi"><span>热域完整性</span><strong>{ts ? (ts.domain_ok ? 'DOMAIN OK' : '域异常') : '—'}</strong></div>
      <div className="ec-kpi"><span>代表 P_π</span><strong>{fmt(first.p_pi_mw, 2)} <small>mW</small></strong></div>
      <div className="ec-kpi"><span>核心温升 ΔT</span><strong>{fmt(first.delta_t_core_k, 1)} <small>K</small></strong></div>
      <div className="ec-kpi"><span>邻臂热串扰</span><strong>{typeof first.crosstalk_pct === 'number' && Number.isFinite(first.crosstalk_pct) ? `${fmt(first.crosstalk_pct, 2)} %` : typeof first.crosstalk_ratio === 'number' && Number.isFinite(first.crosstalk_ratio) ? `${(first.crosstalk_ratio * 100).toFixed(2)} %` : '—'}</strong></div>
    </div>
    <V2ParetoPanel run={run} cornerId={cornerId} selectedCandidates={selectedCandidates} onSelectCandidate={onSelectCandidate} />
  </div>;
}

function V2CircuitSummaryStrip({ run, cornerId, compact = false }: { run: Run; cornerId: string; compact?: boolean }) {
  const cs = isRecord(run.result?.circuit_summary) ? recordEntries<number>(run.result.circuit_summary.metrics_map) : undefined;
  const candRows = objectItems<CandidateResult>(run.result?.candidate_results);
  const row = candRows.find(r => r.corner_id === cornerId) ?? candRows[0];
  const m = { ...recordEntries<number>(row?.metrics_map), ...(cs ?? {}) };
  const keys = ['fsr_nm', 'q_factor', 'extinction_ratio_db', 'insertion_loss_db', 'bandwidth_3db_nm', 'group_delay_ps'] as const;
  const present = keys.filter(k => Number.isFinite(m[k]));
  if (!present.length && !cs) return null;
  return <div className={`ec-circuit-strip ${compact ? 'compact' : ''}`} aria-label="电路与谐振汇总指标">
    {present.map(k => <span key={k}>
      <small>{metricDisplayLabel(k)}</small>
      <strong>{k === 'q_factor' ? fmt(m[k], 0) : fmt(m[k], 3)}</strong>
    </span>)}
  </div>;
}

function V2ParetoPanel({ run, cornerId, selectedCandidates, onSelectCandidate }: {
  run: Run;
  cornerId: string;
  selectedCandidates: string[];
  onSelectCandidate: (id: string, additive?: boolean) => void;
}) {
  const [xOverride, setXOverride] = useState<string>('');
  const [yOverride, setYOverride] = useState<string>('');
  const pareto: ParetoData | null = useMemo(() => paretoScatter(run, cornerId, xOverride || undefined, yOverride || undefined), [run, cornerId, xOverride, yOverride]);

  if (!pareto || !pareto.points.length) {
    return <div className="ec-empty-row"><Info size={18} /><span>至少需要两个持久化数值指标才能绘制 Pareto 权衡散点。</span></div>;
  }

  const w = 520, h = 195, left = 56, right = 18, top = 16, bottom = 36;
  const iw = w - left - right, ih = h - top - bottom;
  const xBounds = paretoBounds(pareto.points.map(p => p.x));
  const yBounds = paretoBounds(pareto.points.map(p => p.y));
  const px = (v: number) => left + normCoord(v, xBounds.lo, xBounds.hi) * iw;
  const py = (v: number) => top + (1 - normCoord(v, yBounds.lo, yBounds.hi)) * ih;
  const frontier = pareto.points.filter(p => p.pareto).sort((a, b) => a.x - b.x);
  const frontierPath = frontier.length > 1 ? frontier.map((p, i) => `${i ? 'L' : 'M'}${px(p.x).toFixed(1)},${py(p.y).toFixed(1)}`).join(' ') : '';

  return <div className="ec-pareto-wrap">
    <div className="ec-pareto-controls">
      <label>X 轴
        <select aria-label="Pareto X 轴指标" value={pareto.xMetric} onChange={e => setXOverride(e.target.value)}>
          {pareto.availableMetrics.map(k => <option key={k} value={k}>{metricDisplayLabel(k)}</option>)}
        </select>
      </label>
      <label>Y 轴
        <select aria-label="Pareto Y 轴指标" value={pareto.yMetric} onChange={e => setYOverride(e.target.value)}>
          {pareto.availableMetrics.map(k => <option key={k} value={k}>{metricDisplayLabel(k)}</option>)}
        </select>
      </label>
      <span className="ec-pareto-legend">
        <i className="dot pareto" />Pareto 前沿
        <i className="dot normal" />常规候选
        <i className="dot invalid" />物理无效
      </span>
    </div>
    <svg className="ec-pareto-svg" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Pareto 权衡散点：${pareto.xLabel} vs ${pareto.yLabel}`}>
      <rect className="ec-axis-border" x={left} y={top} width={iw} height={ih} />
      {yBounds.ticks.map((val, i) => <g key={i}>
        <line className="ec-grid-line" x1={left} x2={w - right} y1={py(val)} y2={py(val)} />
        <text className="ec-axis-label" x={left - 6} y={py(val) + 4} textAnchor="end">{fmt(val, 2)}</text>
      </g>)}
      {xBounds.ticks.map((val, i) => <g key={i}>
        <line className="ec-grid-line vertical" x1={px(val)} x2={px(val)} y1={top} y2={h - bottom} />
        <text className="ec-axis-label" x={px(val)} y={h - bottom + 15} textAnchor="middle">{fmt(val, 2)}</text>
      </g>)}
      {frontierPath && <path d={frontierPath} fill="none" stroke="var(--ec-accent)" strokeWidth={1.6} strokeDasharray="4 3" opacity={0.85} />}
      {pareto.points.map(p => {
        const chosen = selectedCandidates.includes(p.candidate_id);
        const fill = p.physically_invalid ? 'var(--danger, #efa09a)' : p.pareto ? 'var(--ec-accent)' : '#5b9cff';
        return <g key={`${p.candidate_id}-${p.corner_id}`} className="ec-pareto-dot" onClick={e => onSelectCandidate(p.candidate_id, e.shiftKey || e.ctrlKey || e.metaKey)}>
          <title>{`${p.candidate_id} (${p.corner_id}): ${pareto.xLabel}=${fmt(p.x, 3)}, ${pareto.yLabel}=${fmt(p.y, 3)}${p.physically_invalid ? ' [物理无效]' : p.pareto ? ' [Pareto 前沿]' : ''}`}</title>
          <circle cx={px(p.x)} cy={py(p.y)} r={chosen ? 6 : p.pareto ? 5 : 4} fill={fill} stroke={chosen ? 'var(--ec-text)' : 'var(--ec-bg)'} strokeWidth={1.5} />
          <text className="ec-axis-label" x={px(p.x) + 7} y={py(p.y) + 3}>{p.candidate_id}</text>
        </g>;
      })}
      <text className="ec-axis-title" x={left + iw / 2} y={h - 4} textAnchor="middle">{pareto.xLabel} ({pareto.xLowerBetter ? '越低越好' : '越高越好'})</text>
      <text className="ec-axis-title" x={14} y={top + ih / 2} textAnchor="middle" transform={`rotate(-90 14 ${top + ih / 2})`}>{pareto.yLabel}</text>
    </svg>
  </div>;
}

export function V2DiagnosisCard({ run, events, onIterate, onDownloadArtifact, busy }: {
  run: Run;
  events: RunEvent[];
  onIterate: (request: string, options?: Partial<Omit<ComposerSeed, 'key' | 'request'>>) => void;
  onDownloadArtifact?: (artifact: ArtifactRef) => void;
  busy?: boolean;
}) {
  const diag = useMemo(() => buildTwoTierDiagnosis(run, events), [run, events]);
  const spec = run.spec as SpecV2 | undefined;
  const artifacts = objectItems<ArtifactRef>(run.result?.produced_artifacts);
  if (!diag) return <div className="ec-empty-row"><Info size={18} /><span>尚无诊断信息。</span></div>;

  return <div className="ec-diagnosis-card">
    <div className="ec-diag-columns">
      <section className={`ec-diag-tier tier1 status-${diag.tier1.status}`}>
        <header>
          {diag.tier1.status === 'fail' ? <ShieldAlert size={15} /> : diag.tier1.status === 'pass' ? <ShieldCheck size={15} /> : <TriangleAlert size={15} />}
          <h3>Tier 1 · 仿真有效性门禁</h3>
          <span className="ec-diag-pill">{diag.tier1.status === 'fail' ? '否决' : diag.tier1.status === 'pass' ? '通过' : '待复核'}</span>
        </header>
        <p className="ec-diag-verdict">{diag.tier1.verdictLabel}</p>
        {diag.tier1.telemetry && <div className="ec-diag-kv">
          <span>收敛状态：<strong>{asText(diag.tier1.telemetry.status) || '—'}</strong></span>
          <span>残差：<strong>{typeof diag.tier1.telemetry.residual === 'number' && Number.isFinite(diag.tier1.telemetry.residual) ? diag.tier1.telemetry.residual.toExponential(2) : '—'}</strong></span>
          <span>发散：<strong>{diag.tier1.telemetry.diverged ? '是' : '否'}</strong></span>
          {diag.tier1.peakColumnPower !== null && <span>最大列功率：<strong>{diag.tier1.peakColumnPower.toFixed(4)}</strong></span>}
        </div>}
        {diag.tier1.allGates.length > 0 ? <ul className="ec-gate-list">
          {diag.tier1.allGates.map((g, idx) => {
            const gateId = asText(g.gate_id, '—');
            const gateStatus = asText(g.status, '—');
            return <li key={asText(g.gate_id) || idx} className={`gate-${asText(g.status)}`}>
              <strong>{gateId}</strong>
              <span>{gateStatus}</span>
              {typeof g.measured === 'number' && Number.isFinite(g.measured) && <em>实测 {g.measured.toPrecision(4)}{typeof g.threshold === 'number' && Number.isFinite(g.threshold) ? ` / 阈值 ${g.threshold}` : ''}</em>}
            </li>;
          })}
        </ul> : <p className="ec-muted-line">尚未生成 Go evidence_bundle 门禁清单。</p>}
        {diag.tier1.setupIssues.length > 0 && <div className="ec-diag-issues">
          <strong>识别到的仿真设置问题：</strong>
          <ul>{diag.tier1.setupIssues.map((issue, idx) => <li key={idx}>{issue}</li>)}</ul>
        </div>}
        {diag.tier1.artifactSha && <code className="ec-diag-sha" title={diag.tier1.artifactSha}>Evidence SHA-256: {diag.tier1.artifactSha.slice(0, 16)}…</code>}
      </section>

      <section className="ec-diag-tier tier2">
        <header>
          <Sparkles size={15} />
          <h3>Tier 2 · 器件物理瓶颈与假设</h3>
          {diag.tier2.recommendedAction && <span className="ec-diag-pill">{diag.tier2.recommendedAction}</span>}
        </header>
        {diag.tier1.status === 'fail' && <p className="ec-diag-warning-note">注意：Tier-1 仿真有效性未通过，建议优先修正仿真设置，不要直接依据当前数据做器件几何结论。</p>}
        {diag.tier2.hypothesis ? <div className="ec-diag-block">
          <strong>可证伪假设</strong>
          <p>{diag.tier2.hypothesis}</p>
        </div> : <p className="ec-muted-line">本次运行未包含 Pi 结构化假设记录（仅显示持久化执行器规则诊断，不凭空推断机理）。</p>}
        {diag.tier2.lossAttribution && <div className="ec-diag-block"><strong>损耗归因</strong><p>{diag.tier2.lossAttribution}</p></div>}
        {diag.tier2.bottlenecks.length > 0 && <div className="ec-diag-block"><strong>物理瓶颈</strong><ul>{diag.tier2.bottlenecks.map((b, i) => <li key={i}>{b}</li>)}</ul></div>}
        {diag.tier2.workerNotes.length > 0 && <div className="ec-diag-block">
          <strong>执行器规则提示 (result.diagnosis)</strong>
          <ul>{diag.tier2.workerNotes.map((note, i) => <li key={i}>{note}</li>)}</ul>
        </div>}
      </section>
    </div>

    <div className="ec-diag-footer">
      <div className="ec-artifacts-bar">
        <span><FileCode2 size={13} /> 产生产物 ({artifacts.length})</span>
        {artifacts.length > 0 ? artifacts.map((art, idx) => {
          const assetId = asText(art.asset_id);
          const sha = asText(art.sha256);
          const role = asText(art.role, 'artifact');
          return <button
            key={assetId || idx}
            type="button"
            className="ec-artifact-chip"
            title={`下载 ${role} (${assetId}) SHA-256: ${sha || '无'}`}
            disabled={!onDownloadArtifact || busy}
            onClick={() => onDownloadArtifact?.(art)}
          >
            <Download size={12} />
            <strong>{role}</strong>
            <code>{sha ? sha.slice(0, 8) : assetId.slice(0, 10)}</code>
          </button>;
        }) : <small>无 .sparam / .mat 导出产物</small>}
      </div>
      <button
        type="button"
        className="button button-primary button-small"
        disabled={busy}
        onClick={() => onIterate(diag.followUpRequest, {
          parent: run,
          specVersion: '2.0',
          engine: diag.suggestedEngine ?? spec?.engine,
          devicePack: spec?.device_pack,
          upstreamArtifacts: artifacts,
        })}
      >
        <GitBranch size={13} />采纳建议派生下一轮待审实验
      </button>
    </div>
  </div>;
}

function V2CandidateTable({ run, cornerId, selectedCandidates, onSelectCandidate }: {
  run: Run;
  cornerId: string;
  selectedCandidates: string[];
  onSelectCandidate: (id: string, additive?: boolean) => void;
}) {
  const rows: CandidateResult[] = objectItems<CandidateResult>(run.result?.candidate_results).filter(r => r.corner_id === cornerId);
  if (!rows.length) return <div className="ec-empty-row"><Table2 size={19} /><span>该角点尚无候选指标。计划参数不会被当作仿真结果。</span></div>;
  const spec = run.spec as SpecV2 | undefined;
  const specGoals = objectItems<GoalV2>(spec?.goals_v2);
  const specParams = objectItems<ParameterDef>(spec?.parameters);
  const goalMetrics = specGoals.map(g => asText(g.metric)).filter(Boolean);
  const metricKeys = [...new Set([...goalMetrics, ...rows.flatMap(r => Object.keys(recordEntries(r.metrics_map)))])].slice(0, 6);
  const candMap = new Map(objectItems<CandidateTuple>(spec?.candidates).map(c => [asText(c.id), recordEntries<number>(c.values)]));
  const allCands = availableV2Candidates(run);

  return <><table className="ec-data-table ec-candidate-table">
    <thead><tr>
      <th>#</th>
      <th>候选 ID</th>
      {specParams.slice(0, 3).map((p, idx) => <th key={asText(p.name) || idx}>{asText(p.name)} <small>({asText(p.unit)})</small></th>)}
      {metricKeys.map(k => <th key={k}>{k}</th>)}
      <th>数值 / 物理门禁</th>
    </tr></thead>
    <tbody>{rows.map((row, idx) => {
      const candIdRaw = asText(row.candidate_id);
      const candId = candIdRaw || '—';
      const rowCorner = asText(row.corner_id);
      const vals = candMap.get(candIdRaw);
      const failedGates = validGateIds(row.failed_gates);
      const rowMetrics = recordEntries<number>(row.metrics_map);
      const rowVerdicts = recordEntries<boolean>(row.goal_verdicts);
      const invalid = failedGates.length > 0 || run.result?.physics_status === 'physically_invalid';
      return <tr key={`${candIdRaw || idx}-${rowCorner}`} className={candIdRaw && selectedCandidates.includes(candIdRaw) ? 'selected' : ''} tabIndex={0} onClick={e => candIdRaw && onSelectCandidate(candIdRaw, e.shiftKey || e.ctrlKey || e.metaKey)} onKeyDown={e => { if (candIdRaw && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onSelectCandidate(candIdRaw, e.shiftKey || e.ctrlKey || e.metaKey); } }}>
        <td><span className="ec-index">{idx + 1}</span></td>
        <td><i className="ec-series-dot" style={{ background: spectrumColors[Math.max(0, allCands.indexOf(candIdRaw)) % spectrumColors.length] }} /><strong>{candId}</strong></td>
        {specParams.slice(0, 3).map((p, pIdx) => <td key={asText(p.name) || pIdx}>{fmt(vals?.[asText(p.name)], 3)}</td>)}
        {metricKeys.map(k => {
          const goal = specGoals.find(g => g.metric === k);
          const missed = goal ? rowVerdicts[goal.id] === false : false;
          return <td key={k} className={missed ? 'miss' : ''}>{fmt(rowMetrics[k], 3)}</td>;
        })}
        <td>
          <span className={`ec-target-state ${invalid ? 'miss' : row.numeric_passes ? 'pass' : ''}`} title={failedGates.join(', ')}>
            {invalid ? <TriangleAlert size={12} /> : row.numeric_passes ? <Check size={12} /> : <CircleDot size={11} />}
            {invalid ? `门禁否决 (${failedGates.length || 1})` : row.numeric_passes ? '数值达标 · 待复核' : '未达标'}
          </span>
        </td>
      </tr>;
    })}</tbody>
  </table>
  <div className="ec-table-footnote">
    当前角点：{cornerId}。数值达标（numeric_passes）不等于物理收敛签收（physics_ok）；物理门禁失败的候选保留原始读数且标记否决。
  </div></>;
}

function V2RunComparison({ run, baseline, onCompare }: { run: Run; baseline?: Run; onCompare: () => void }) {
  const [showUnchanged, setShowUnchanged] = useState(false);
  const assessment = compareCompatibility(run, baseline);
  const specs = compareSpec(run.spec, baseline?.spec);
  const metricRows = compareV2Metrics(run, baseline);
  if (!baseline) return <div className="ec-empty-row"><GitCompare size={18} /><span>选择另一次实际运行，核对规范差异与同引擎数值变化。</span><button type="button" className="ec-text-button" onClick={onCompare}>选择运行 <ArrowRight size={13} /></button></div>;

  return <div className="ec-comparison-detail">
    <div className="ec-diff-heading">
      <div><span>当前</span><strong title={asText(run.id)}>{asText(run.title)}</strong><ArrowRight size={13} /><span>基线</span><strong title={asText(baseline.id)}>{asText(baseline.title)}</strong></div>
      <button type="button" className="ec-text-button" onClick={onCompare}>更换对照</button>
    </div>
    <div className={`ec-diff-status ${assessment.compatible ? 'aligned' : 'warning'}`}>
      {assessment.compatible ? <Check size={14} /> : <TriangleAlert size={14} />}
      <span>{assessment.compatible ? '引擎、器件包、波段网格与结果来源一致；差值仅反映数值变化，不构成独立物理证明。' : assessment.reasons.join(' ')}</span>
    </div>
    {assessment.warnings.map(warning => <div className="ec-diff-warning" key={warning}><Info size={13} />{warning}</div>)}
    <div className="ec-diff-subhead">
      <h3>实验规范 <span>{specs.filter(s => s.changed).length} 项变化</span></h3>
      <label><input type="checkbox" checked={showUnchanged} onChange={e => setShowUnchanged(e.target.checked)} />显示不变项</label>
    </div>
    <table className="ec-data-table ec-diff-table">
      <thead><tr><th>字段</th><th>基线</th><th>当前</th></tr></thead>
      <tbody>
        {specs.filter(s => showUnchanged || s.changed).map(row => <tr className={row.changed ? 'changed' : ''} key={row.key}><td>{row.label}</td><td>{row.baseline}</td><td>{row.current}</td></tr>)}
        {!showUnchanged && !specs.some(s => s.changed) && <tr><td colSpan={3}>已保存的规范字段相同。</td></tr>}
      </tbody>
    </table>
    <div className="ec-diff-subhead"><h3>指标差异 <span>当前 − 基线</span></h3></div>
    {metricRows.length ? <table className="ec-data-table ec-diff-table">
      <thead><tr><th>候选 / 角点 / 指标</th><th>基线</th><th>当前</th><th>差值</th></tr></thead>
      <tbody>{metricRows.slice(0, 48).map(row => <tr key={`${row.candidate_id}-${row.corner_id}-${row.metric}`}>
        <td><strong>{row.candidate_id}</strong> ({row.corner_id}) · {row.metric}</td>
        <td>{fmt(row.baseline, 3)}</td>
        <td>{fmt(row.current, 3)}</td>
        <td className={row.delta !== null ? '' : 'ec-muted-cell'}>{row.delta !== null ? signed(row.delta, 3) : '不配对'}</td>
      </tr>)}</tbody>
    </table> : <p className="ec-muted-line">等待两次运行返回候选指标。</p>}
  </div>;
}

function V2GeometryView({ run, onSpectra, onExport, busy }: { run: Run; onSpectra: () => void; onExport: () => void; busy?: boolean }) {
  const spec = run.spec as SpecV2 | undefined;
  if (!spec) return <EmptyData icon={Network} title="等待 v2 结构规范" detail="实验计划生成后，这里展示引擎、器件包、材料栈、参数映射与上游产物指纹。" />;
  const src = isRecord(spec.project_source) ? spec.project_source : undefined;
  const dims: [string, string][] = [
    ['求解引擎', ENGINE_META[spec.engine]?.label ?? asText(spec.engine, 'v2')],
    ['器件包', asText(spec.device_pack)],
    ['工程来源', src?.mode === 'uploaded_asset' ? `上传工程 ${asText(src.asset_id)}` : `参数化构建器 ${asText(src?.builder_id, '—')}`],
    ['材料栈', typeof src?.stack_id === 'string' && src.stack_id ? (STACK_LABELS[src.stack_id as keyof typeof STACK_LABELS] || src.stack_id) : '未指定'],
    ['波长网格', spec.wavelength_nm ? `${spec.wavelength_nm.start}–${spec.wavelength_nm.stop} nm · ${spec.wavelength_nm.points} 点` : '无光学网格 (HEAT)'],
    ['计划工况', `${objectItems(spec.candidates).length} 候选 × ${objectItems(spec.corners).length} 角点 = ${spec.max_trials}`],
    ['执行模式', `${asText(spec.execution_mode)}${asText(spec.fidelity_tier) ? ' · ' + asText(spec.fidelity_tier) : ''}`],
    ['求解器设置', spec.solver_settings ? JSON.stringify(spec.solver_settings) : '默认'],
  ];
  const upstreamArtifacts = objectItems<ArtifactRef>(spec.upstream_artifacts);
  const specAssumptions = stringItems(spec.assumptions);
  return <div className="ec-secondary-view">
    <div className="ec-spec-heading">
      <Layers3 size={18} />
      <div><h3>{asText(spec.template)} · {engineShortLabel(spec.engine)}</h3><p>SPEC v{asText(spec.version)} · {asText(spec.device_pack)}</p></div>
      <span className="ec-state-tag">规范已归档</span>
    </div>
    <dl className="ec-dimensions">{dims.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    {!!upstreamArtifacts.length && <section className="ec-v2-subcard">
      <h3>上游产物 SHA-256 锁定</h3>
      <div className="sha-list">{upstreamArtifacts.map((a, idx) => {
        const assetId = asText(a.asset_id);
        const sha = asText(a.sha256);
        return <span key={assetId || idx} className="sha-chip" title={sha || assetId}>{asText(a.role)} · {assetId}{sha ? ` · ${sha}` : ''}</span>;
      })}</div>
    </section>}
    <section className="ec-evidence-gap">
      <Network size={28} />
      <h3>2D / 3D 空间几何与网格数组尚未流式接入</h3>
      <p>当前协议保留了完整的参数映射、材料栈 ID、求解器设置与源工程 SHA-256，但不包含空间网格剖分数组，因此不绘制示意版图。</p>
      <div className="ec-evidence-actions">
        <button type="button" className="ec-outline-button" onClick={onSpectra}>返回结果视图 <ArrowRight size={14} /></button>
        <button type="button" className="ec-text-button" disabled={busy} onClick={onExport}><Download size={14} />导出实验记录</button>
      </div>
    </section>
    {!!specAssumptions.length && <section className="ec-spec-assumptions"><h3>计划中记录的假设</h3><ul>{specAssumptions.map((a, i) => <li key={i}>{a}</li>)}</ul></section>}
  </div>;
}

function V2ModalDetailsView({ run, cornerId, onSpectra, onExport, busy }: { run: Run; cornerId: string; onSpectra: () => void; onExport: () => void; busy?: boolean }) {
  const result = run.result;
  const candRows = objectItems<CandidateResult>(result?.candidate_results);
  const hasMode = Boolean(objectItems<ModeRow>(result?.mode_table).length || candRows.some(r => 'neff' in recordEntries(r.metrics_map)));
  const hasThermal = Boolean(isRecord(result?.thermal_summary) || candRows.some(r => 'p_pi_mw' in recordEntries(r.metrics_map)));
  const hasCircuit = Boolean(isRecord(result?.circuit_summary) || candRows.some(r => { const rm = recordEntries(r.metrics_map); return 'fsr_nm' in rm || 'q_factor' in rm; }));
  if (!hasMode && !hasThermal && !hasCircuit) {
    return <FieldsView run={run} onSpectra={onSpectra} onExport={onExport} busy={busy} />;
  }
  const corners = availableV2Corners(run);
  return <div className="ec-secondary-view">
    {hasMode && <V2ModeDispersionView run={run} cornerId={cornerId} corners={corners} onCornerChange={() => {}} />}
    {hasThermal && <section className="ec-v2-subcard">
      <h3>热光汇总 (thermal_summary)</h3>
      <dl className="ec-dimensions">
        <div><dt>T_min</dt><dd>{fmt(result?.thermal_summary?.min_k, 2)} K</dd></div>
        <div><dt>T_max</dt><dd>{fmt(result?.thermal_summary?.max_k, 2)} K</dd></div>
        <div><dt>热域检查</dt><dd>{result?.thermal_summary ? (result.thermal_summary.domain_ok ? 'domain_ok = true' : 'domain_ok = false') : '—'}</dd></div>
        <div><dt>物理门禁状态</dt><dd>{asText(result?.physics_status) || '—'}</dd></div>
      </dl>
    </section>}
    {hasCircuit && <section className="ec-v2-subcard">
      <h3>电路与谐振汇总 (circuit_summary)</h3>
      <V2CircuitSummaryStrip run={run} cornerId={cornerId} />
    </section>}
    <section className="ec-evidence-gap">
      <ScanLine size={24} />
      <h3>未提供空间 E / H 场二维切片</h3>
      <p>上方数据全部来自持久化标量表（mode_table / thermal_summary / circuit_summary）。未返回场数组时绝不生成伪造场图。</p>
      <div className="ec-evidence-actions">
        <button type="button" className="ec-outline-button" onClick={onSpectra}>返回主视图 <ArrowRight size={14} /></button>
        <button type="button" className="ec-text-button" disabled={busy} onClick={onExport}><Download size={14} />导出实验记录</button>
      </div>
    </section>
  </div>;
}

function V2MatrixView({ run, selectedCandidates, onInspect }: { run: Run; selectedCandidates: string[]; onInspect: (cid: string, kid: string) => void }) {
  const spec = run.spec as SpecV2 | undefined;
  if (!spec) return <EmptyData icon={Table2} title="等待 v2 参数矩阵" detail="规范生成后将列出所有 (candidate, corner) 显式试验元组。" />;
  const rowMap = new Map(objectItems<CandidateResult>(run.result?.candidate_results).map(r => [`${asText(r.candidate_id)}::${asText(r.corner_id)}`, r]));
  const specCandidates = objectItems<CandidateTuple>(spec.candidates);
  const specCorners = objectItems<CornerDef>(spec.corners);
  const specParams = objectItems<ParameterDef>(spec.parameters);
  const trials = specCandidates.flatMap(cand => specCorners.map(corner => ({ cand, corner, row: rowMap.get(`${asText(cand.id)}::${asText(corner.id)}`) })));
  const goalKeys = objectItems<GoalV2>(spec.goals_v2).map(g => asText(g.metric)).filter(Boolean).slice(0, 4);

  return <div className="ec-matrix-view">
    <div className="ec-matrix-summary">
      <span><strong>{specCandidates.length}</strong> 组候选</span>
      <span><strong>{specCorners.length}</strong> 个角点</span>
      <span><strong>{trials.filter(t => t.row).length} / {trials.length}</strong> 条试验已返回</span>
    </div>
    <div className="ec-matrix-scroll">
      <table className="ec-data-table">
        <thead><tr>
          <th>候选</th>
          <th>角点</th>
          {specParams.slice(0, 3).map((p, idx) => <th key={asText(p.name) || idx}>{asText(p.name)} <small>({asText(p.unit)})</small></th>)}
          {goalKeys.map(k => <th key={k}>{k}</th>)}
          <th>状态</th>
          <th />
        </tr></thead>
        <tbody>{trials.map(({ cand, corner, row }, idx) => {
          const candId = asText(cand.id);
          const cornerId = asText(corner.id);
          const failedGates = validGateIds(row?.failed_gates);
          const candVals = recordEntries<number>(cand.values);
          const cornerOffsets = recordEntries<number>(corner.offsets);
          const rowMetrics = recordEntries<number>(row?.metrics_map);
          const invalid = Boolean(row && (failedGates.length > 0 || run.result?.physics_status === 'physically_invalid'));
          return <tr key={`${candId || idx}-${cornerId}`} className={candId && selectedCandidates.includes(candId) ? 'selected' : ''}>
            <td><strong>{candId || '—'}</strong></td>
            <td>{cornerId || '—'}</td>
            {specParams.slice(0, 3).map((p, pIdx) => <td key={asText(p.name) || pIdx}>{fmt((candVals[asText(p.name)] ?? 0) + (cornerOffsets[asText(p.name)] ?? 0), 3)}</td>)}
            {goalKeys.map(k => <td key={k}>{fmt(rowMetrics[k], 3)}</td>)}
            <td><span className={`ec-target-state ${invalid ? 'miss' : row?.numeric_passes ? 'pass' : ''}`}>
              {!row ? '未返回' : invalid ? '门禁否决' : row.numeric_passes ? '数值达标' : '未达标'}
            </span></td>
            <td><button type="button" className="ec-text-button" disabled={!row} onClick={() => onInspect(candId, cornerId)}>查看 <ArrowRight size={12} /></button></td>
          </tr>;
        })}</tbody>
      </table>
    </div>
    <p className="ec-table-footnote">每一行对应一个显式 (candidate_id, corner_id) 试验元组（无笛卡尔展开）。</p>
  </div>;
}

// ============================================================================
// Spec v1.0 Views (Preserved 100% unchanged for mzi-width-sweep compatibility)
// ============================================================================

interface Curve { key: string; width: number; field: SpectrumField; spectrum: Spectrum; baseline: boolean; color: string }

function SpectraView({ run, compareRun, selectedWidths, onSelectWidth, onWidthsChange, corner, corners, onCornerChange, metric, onMetricChange }: {
  run?: Run; compareRun?: Run; selectedWidths: number[]; onSelectWidth: (width: number, additive?: boolean) => void; onWidthsChange: (widths: number[]) => void;
  corner: number; corners: number[]; onCornerChange: (corner: number) => void; metric: PlotMetric; onMetricChange: (metric: PlotMetric) => void;
}) {
  const plotRef = useRef<HTMLDivElement>(null);
  const clipId = `ec-clip-${useId().replace(/:/g, '')}`;
  const [cursor, setCursor] = useState<{ runId: string; wavelength: number } | null>(null);
  const widths = useMemo(() => availableWidths(run), [run]);
  const allWidths = useMemo(() => [...widths, ...availableWidths(compareRun).filter(w => !widths.includes(w))], [widths, compareRun]);
  const currentSpectra = useMemo(() => validSpectraAtCorner(run, corner), [run, corner]);
  const baselineSpectra = useMemo(() => validSpectraAtCorner(compareRun, corner), [compareRun, corner]);
  const box = useBox(plotRef, { width: 760, height: 360 }, currentSpectra.length > 0);
  const incomplete = useMemo(() => run?.result ? (run.spec?.widths_um ?? []).map(width => ({ width, ...candidateIntegrity(run, width) })).filter(row => !row.valid) : [], [run]);
  const assessment = useMemo(() => compareCompatibility(run, compareRun), [run, compareRun]);
  const primary = selectedWidths.length ? currentSpectra.find(s => selectedWidths.includes(s.width_um)) : currentSpectra[0];
  const nominalSpectra = useMemo(() => validSpectraAtCorner(run, 0), [run]);
  const shift = useMemo(() => worstContrastShift(run, selectedWidths), [run, selectedWidths]);
  const goToShift = () => {
    if (!shift || !run) return;
    onMetricChange('er');
    onWidthsChange([shift.width]);
    onCornerChange(shift.corner);
    setCursor({ runId: run.id, wavelength: shift.wavelength });
  };
  const primaryPoints = useMemo(() => primary ? finitePoints(primary) : [], [primary]);
  const allCurrentPoints = useMemo(() => currentSpectra.flatMap(s => finitePoints(s)), [currentSpectra]);
  const lowX = allCurrentPoints.length ? Math.min(...allCurrentPoints.map(p => p.wavelength_nm)) : 0;
  const highX = allCurrentPoints.length ? Math.max(...allCurrentPoints.map(p => p.wavelength_nm)) : 1;
  const desiredWavelength = cursor && cursor.runId === run?.id ? cursor.wavelength : (lowX / 2 + highX / 2);
  const readout = nearestPoint(primaryPoints, Math.max(lowX, Math.min(highX, desiredWavelength)));
  const curves = useMemo<Curve[]>(() => {
    const fields: SpectrumField[] = metric === 'er' ? ['er_db'] : metric === 'il' ? ['il_db'] : ['p3', 'p4'];
    return [{ spectra: currentSpectra, baseline: false }, { spectra: baselineSpectra, baseline: true }].flatMap(({ spectra, baseline }) => spectra.flatMap(s => fields.map(field => ({ key: `${baseline ? 'b' : 'c'}-${s.width_um}-${field}`, width: s.width_um, field, spectrum: { ...s, points: finitePoints(s) }, baseline, color: spectrumColors[Math.max(0, allWidths.indexOf(s.width_um)) % spectrumColors.length] }))));
  }, [metric, currentSpectra, baselineSpectra, allWidths]);
  const threshold = metric === 'er' ? run?.spec?.goals?.nominal_er_db : metric === 'il' ? run?.spec?.goals?.max_il_db : undefined;
  const scale = useMemo(() => {
    const values = curves.flatMap(c => c.spectrum.points.filter(p => p.wavelength_nm >= lowX && p.wavelength_nm <= highX).map(p => p[c.field]));
    if (threshold !== undefined && Number.isFinite(threshold)) values.push(threshold);
    if (!values.length) return { low: 0, high: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
    const min = values.reduce((a,b) => Math.min(a,b), metric === 'power' ? 0 : Infinity);
    const max = values.reduce((a,b) => Math.max(a,b), metric === 'power' ? 1 : -Infinity);
    const diff = max - min;
    if (!Number.isFinite(diff)) {
      const b = paretoBounds(values);
      return { low: metric === 'power' ? Math.max(0, b.lo) : b.lo, high: b.hi, ticks: b.ticks };
    }
    const padding = Math.max(diff * 0.06, metric === 'power' ? 0.03 : 0.1);
    const rough = (diff + 2 * padding) / 4;
    const magnitude = 10 ** Math.floor(Math.log10(rough));
    const step = ([1, 2, 2.5, 5, 10].find(n => n >= rough / magnitude) ?? 10) * magnitude;
    const low = metric === 'power' ? 0 : Math.floor((min - padding) / step) * step;
    const high = Math.ceil((max + padding) / step) * step;
    if (!Number.isFinite(low) || !Number.isFinite(high)) {
      const b = paretoBounds(values);
      return { low: metric === 'power' ? Math.max(0, b.lo) : b.lo, high: b.hi, ticks: b.ticks };
    }
    return { low, high, ticks: Array.from({ length: Math.min(20, Math.max(2, Math.round((high - low) / step) + 1)) }, (_, i) => low + (high - low) * i / Math.max(1, Math.min(20, Math.max(2, Math.round((high - low) / step) + 1)) - 1)) };
  }, [curves, threshold, lowX, highX, metric]);
  const plotWidth = Math.max(box.width, 280), plotHeight = Math.max(box.height, 180);
  const left = 66, right = 24, top = 18, bottom = 43;
  const innerWidth = plotWidth - left - right, innerHeight = plotHeight - top - bottom;
  const x = (lambda: number) => left + normCoord(lambda, lowX, highX) * innerWidth;
  const y = (value: number) => top + (1 - normCoord(value, scale.low, scale.high)) * innerHeight;
  const paths = useMemo(() => curves.map(curve => ({ ...curve, path: curve.spectrum.points.map((point, index) => `${index ? 'L' : 'M'}${(left + normCoord(point.wavelength_nm, lowX, highX) * innerWidth).toFixed(2)},${(top + (1 - normCoord(point[curve.field], scale.low, scale.high)) * innerHeight).toFixed(2)}`).join(' ') })), [curves, left, lowX, highX, innerWidth, innerHeight, scale]);
  const xTickCount = plotWidth < 450 ? 4 : 6;
  const xTicks = Array.from({ length: xTickCount }, (_, index) => {
    const t = index / (xTickCount - 1);
    return lowX * (1 - t) + highX * t;
  });
  const cursorFromPointer = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (!run || !primaryPoints.length) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const px = (event.clientX - rect.left) / rect.width * plotWidth;
    if (px < left || px > plotWidth - right) return;
    const point = nearestPoint(primaryPoints, lowX + (px - left) / innerWidth * (highX - lowX));
    if (point) setCursor({ runId: run.id, wavelength: point.wavelength_nm });
  };
  const selectedIndex = readout ? primaryPoints.findIndex(p => p.wavelength_nm === readout.wavelength_nm) : 0;

  const nominal = corner === 0 ? undefined : nominalSpectra.find(s => s.width_um === primary?.width_um)?.points[selectedIndex];
  const delta = nominal && readout && sameSample(nominal.wavelength_nm, readout.wavelength_nm)
    ? readout.er_db - nominal.er_db : undefined;

  return <section className="ec-chart-section" aria-label="归档结果光谱与读数">
    <div className="ec-chart-controls"><div className="ec-metric-switch" aria-label="光谱指标">{(['er', 'il', 'power'] as const).map(value => <button type="button" className={metric === value ? 'active' : ''} aria-pressed={metric === value} onClick={() => onMetricChange(value)} key={value}>{value === 'er' ? '对比度' : value === 'il' ? '插损' : '功率'}</button>)}</div><div className="ec-corner-switch" aria-label="工艺偏差角点">{corners.map(value => <button type="button" className={corner === value ? 'active' : ''} aria-pressed={corner === value} onClick={() => onCornerChange(value)} key={value}>{cornerLabel(value)}</button>)}</div>{shift && <button type="button" className="ec-text-button ec-jump" onClick={goToShift}
      title="按当前候选逐点比较偏差与名义工况，定位绝对变化最大的波长">定位最大变化<ArrowRight size={13}/></button>}<span className="ec-chart-definition">{run?.spec?.drive_policy === 'fixed_nominal' ? '固定名义驱动' : asText(run?.spec?.drive_policy) || '等待规范'} · P₃ 目标输出</span></div>
    {incomplete.length > 0 && <div className="ec-integrity-warning" title={incomplete.map(row => `w=${row.width} μm：${row.reasons.join('；')}`).join('\n')}><TriangleAlert size={13} /><span>{incomplete.length} 个候选数据不完整或不一致；无效光谱未绘制、汇总判定已停用。</span></div>}
    {currentSpectra.length ? <>
      <div className="ec-legend" aria-label="选择要强调的名义宽度">{widths.map((width, index) => <button type="button" className={!isChosen(selectedWidths, width) ? 'muted' : ''} aria-pressed={isChosen(selectedWidths, width)} title="单击聚焦；Shift / Ctrl 多选" onClick={event => onSelectWidth(width, event.shiftKey || event.ctrlKey || event.metaKey)} key={width}><i style={{ background: spectrumColors[index % spectrumColors.length] }} /><span>w = {fmt(width)} <small>μm</small></span></button>)}{selectedWidths.length > 0 && <button type="button" className="ec-reset-selection" onClick={() => onWidthsChange([])}>显示全部</button>}{metric === 'power' && <span className="ec-line-key">实线 P₃ / 短虚线 P₄</span>}
        {threshold !== undefined && <span className="ec-threshold-key">{metric === 'er' ? '名义对比度 ≥' : '名义插损 ≤'} {threshold} dB{corner !== 0 ? ' · 参考' : ''}</span>}</div>
      <div className="ec-plot" ref={plotRef}>
        <svg viewBox={`0 0 ${plotWidth} ${plotHeight}`} role="img" aria-label={`当前运行 ${metric === 'er' ? '两口对比度' : metric === 'il' ? '插入损耗' : '归一化输出功率'}光谱；角点 ${cornerLabel(corner)}，可用下方波长滑块读取实际采样点`} onPointerMove={cursorFromPointer}>
          <title>当前运行的原始光谱；淡色为未选候选，长虚线为所选基线运行</title>
          <defs><clipPath id={clipId}><rect x={left} y={top} width={innerWidth} height={innerHeight} /></clipPath></defs>
          {scale.ticks.map(value => <g key={value}><line className="ec-grid-line" x1={left} x2={plotWidth - right} y1={y(value)} y2={y(value)} /><text className="ec-axis-label" x={left - 10} y={y(value) + 4} textAnchor="end">{fmt(value, metric === 'power' || Math.abs(scale.high - scale.low) < 5 ? 2 : 1)}</text></g>)}
          {xTicks.map(value => <g key={value}><line className="ec-grid-line vertical" x1={x(value)} x2={x(value)} y1={top} y2={plotHeight - bottom} /><text className="ec-axis-label" x={x(value)} y={plotHeight - bottom + 21} textAnchor="middle">{fmt(value, highX - lowX < 10 ? 1 : 0)}</text></g>)}
          <rect className="ec-axis-border" x={left} y={top} width={innerWidth} height={innerHeight} />
          {threshold !== undefined && <g clipPath={`url(#${clipId})`}><line className="ec-threshold" x1={left} x2={plotWidth - right} y1={y(threshold)} y2={y(threshold)} /></g>}
          <g clipPath={`url(#${clipId})`}>
            {paths.filter(p => p.baseline).map(curve => <path key={curve.key} d={curve.path} fill="none" stroke={curve.color} strokeWidth={1.5} strokeDasharray={curve.field === 'p4' ? '8 4 2 4' : '7 5'} opacity={isChosen(selectedWidths, curve.width) ? 0.55 : 0.15} />)}
            {paths.filter(p => !p.baseline).map(curve => <path key={curve.key} d={curve.path} fill="none" stroke={curve.color} strokeWidth={isChosen(selectedWidths, curve.width) ? 2.2 : 1.6} strokeDasharray={curve.field === 'p4' ? '3 4' : undefined} opacity={isChosen(selectedWidths, curve.width) ? 1 : 0.2} strokeLinejoin="round" strokeLinecap="round" />)}
            {readout && <line className="ec-cursor-line" x1={x(readout.wavelength_nm)} x2={x(readout.wavelength_nm)} y1={top} y2={plotHeight - bottom} />}
            {readout && curves.filter(c => !c.baseline && isChosen(selectedWidths, c.width)).map(curve => { const point = nearestPoint(curve.spectrum.points, readout.wavelength_nm); return point ? <circle key={`dot-${curve.key}`} cx={x(point.wavelength_nm)} cy={y(point[curve.field])} r={3.1} stroke={curve.color} className="ec-sample-dot" strokeWidth={1.7} /> : null; })}
          </g>
          <text className="ec-axis-title" x={16} y={top + innerHeight / 2} textAnchor="middle" transform={`rotate(-90 16 ${top + innerHeight / 2})`}>{metric === 'er' ? '对比度 (dB)' : metric === 'il' ? 'IL (dB)' : 'P / Pᵢₙ'}</text>
          <text className="ec-axis-title" x={left + innerWidth / 2} y={plotHeight - 3} textAnchor="middle">λ (nm)</text>
        </svg>
      </div>
      {compareRun && <div className={`ec-comparison-strip ${assessment.compatible ? '' : 'warning'}`}><span className="ec-dashed-key" /><span title={compareRun.title}>基线：{compareRun.title}</span><span>{!baselineSpectra.length ? '基线在该角点没有可绘制的完整光谱' : assessment.compatible ? '数值口径对齐 · 长虚线' : '条件不同 · 仅参考叠加，不计算改善量'}</span></div>}
      <div className="ec-readout" aria-label="对应宽度、角点、波长的实际数据读数"><label><span>读数</span><select aria-label="选择读数对应的名义宽度" value={primary?.width_um ?? ''} onChange={event => onWidthsChange([Number(event.target.value)])}>{!primary && <option value="" disabled>选中候选无有效数据</option>}{currentSpectra.map(s => <option value={s.width_um} key={s.width_um}>w = {fmt(s.width_um)} μm</option>)}</select><ChevronDown size={12} /></label><span className="ec-readout-corner">{cornerLabel(corner)}</span><strong>λ = {fmt(readout?.wavelength_nm, 2)} <small>nm</small></strong><span>P₃ = <b>{fmt(readout?.p3, 5)}</b></span><span>P₄ = <b>{fmt(readout?.p4, 5)}</b></span><span>对比度 <b>{fmt(readout?.er_db)} <small>dB</small></b></span><span>IL <b>{fmt(readout?.il_db, 3)} <small>dB</small></b></span>
        {delta !== undefined && metric === 'er' && <span title="偏差工况对比度 − 同波长名义对比度">较名义值 <b>{signed(delta)} <small>dB</small></b></span>}</div>
      <div className="ec-scrubber"><span>{fmt(primaryPoints[0]?.wavelength_nm, 0)}</span><input type="range" aria-label="波长采样点游标" aria-valuetext={`${fmt(readout?.wavelength_nm, 2)} nm；w ${fmt(primary?.width_um)} μm；${cornerLabel(corner)}`} disabled={!primaryPoints.length} min={0} max={Math.max(0, primaryPoints.length - 1)} step={1} value={Math.max(0, selectedIndex)} onChange={event => { const point = primaryPoints[Number(event.target.value)]; if (point && run) setCursor({ runId: run.id, wavelength: point.wavelength_nm }); }} /><span>{fmt(primaryPoints.at(-1)?.wavelength_nm, 0)} nm</span><span className="ec-sample-note">实际采样 · {primaryPoints.length} 点</span></div>
    </> : <EmptyData icon={Waves} title={run?.result ? '数据不完整，未绘制曲线' : run ? run.status === 'failed' ? '本次运行未返回光谱' : '等待本次实验的光谱' : '选择实验，开始读取证据'} detail={run?.result ? '当前角点没有与规范一致的完整光谱。没有丢弃坏点后连接曲线，请在参数矩阵和数值观察中检查缺失证据。' : asText(run?.error) || (run ? '这里只显示执行器返回的实际数据。任务完成后，曲线与下方指标会一同更新。' : '新建实验，核对并执行后即可查看结果。')} />}
  </section>;
}

function CandidateTable({ run, selectedWidths, onSelectWidth, widths }: { run?: Run; selectedWidths: number[]; onSelectWidth: (width: number, additive?: boolean) => void; widths: number[] }) {
  if (!run?.result) return <div className="ec-empty-row"><Table2 size={19} /><span>尚无候选指标。计划参数不会被当作仿真结果。</span></div>;
  const expected = Array.isArray(run.spec?.widths_um) ? run.spec.widths_um : widths;
  return <><table className="ec-data-table ec-candidate-table"><thead><tr><th aria-label="选择候选">#</th><th>臂宽 w <small>(μm)</small></th><th>最低对比度 <small>(dB)</small></th><th>最大变化 <small>(dB)</small></th><th>最大插损 <small>(dB)</small></th><th>目标</th></tr></thead><tbody>{expected.map((width, index) => {
    const checked = candidateIntegrity(run, width);
    const m = checked.valid ? checked.metric : undefined;
    return <tr key={width} className={selectedWidths.includes(width) ? 'selected' : ''} tabIndex={0} aria-selected={selectedWidths.includes(width)} aria-label={`聚焦 ${width} 微米候选曲线${checked.valid ? '' : '，数据不完整'}`} title={checked.reasons.join('；')} onClick={event => onSelectWidth(width, event.shiftKey || event.ctrlKey || event.metaKey)} onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelectWidth(width, event.shiftKey || event.ctrlKey || event.metaKey); } }}><td><span className="ec-index">{index + 1}</span></td><td><i className="ec-series-dot" style={{ background: spectrumColors[Math.max(0, widths.indexOf(width)) % spectrumColors.length] }} /><strong>{fmt(width)}</strong></td><td className={m && run.spec && m.er_min_db < run.spec.goals.nominal_er_db ? 'miss' : ''}>{fmt(m?.er_min_db)}</td><td className={m && run.spec && m.er_change_max_db > run.spec.goals.max_delta_er_db ? 'miss' : ''}>{fmt(m?.er_change_max_db)}</td><td className={m && run.spec && m.il_max_db > run.spec.goals.max_il_db ? 'miss' : ''}>{fmt(m?.il_max_db, 3)}</td><td><span className={`ec-target-state ${m?.passes ? 'pass' : ''}`}>{m?.passes ? <Check size={12} /> : <CircleDot size={11} />}{!checked.valid ? '数据不完整' : m?.passes ? '满足' : '未满足'}</span></td></tr>;
  })}</tbody></table><div className="ec-table-footnote">对比度 = 10 log₁₀(P₃ / P₄)，取名义全带最小值。变化量按同波长与名义值配对。{run.spec && <> 对比度 ≥ {run.spec.goals.nominal_er_db} · 变化 ≤ {run.spec.goals.max_delta_er_db} · IL ≤ {run.spec.goals.max_il_db} dB。</>}</div></>;
}

function RunComparison({ run, baseline, onCompare }: { run?: Run; baseline?: Run; onCompare: () => void }) {
  const [showUnchanged, setShowUnchanged] = useState(false);
  const assessment = compareCompatibility(run, baseline);
  const specs = compareSpec(run?.spec, baseline?.spec);
  const metrics = compareMetrics(run, baseline);
  if (!baseline) return <div className="ec-empty-row"><GitCompare size={18} /><span>选择另一次实际运行，检查规范与数值差异。</span><button type="button" className="ec-text-button" onClick={onCompare} disabled={!run}>选择运行 <ArrowRight size={13} /></button></div>;
  return <div className="ec-comparison-detail"><div className="ec-diff-heading"><div><span>当前</span><strong title={asText(run?.id)}>{asText(run?.title) || '未选择'}</strong><ArrowRight size={13} /><span>基线</span><strong title={asText(baseline.id)}>{asText(baseline.title)}</strong></div><button type="button" className="ec-text-button" onClick={onCompare}>更换对照</button></div><div className={`ec-diff-status ${assessment.compatible ? 'aligned' : 'warning'}`}>{assessment.compatible ? <Check size={14} /> : <TriangleAlert size={14} />}<span>{assessment.compatible ? '数值定义与采样口径对齐；差值不构成物理改善的独立证明。' : assessment.reasons.join(' ')}</span></div>{assessment.warnings.map(warning => <div className="ec-diff-warning" key={warning}><Info size={13} />{warning}</div>)}<div className="ec-diff-subhead"><h3>实验规范 <span>{specs.filter(s => s.changed).length} 项变化</span></h3><label><input type="checkbox" checked={showUnchanged} onChange={event => setShowUnchanged(event.target.checked)} />显示不变项</label></div>{specs.length ? <table className="ec-data-table ec-diff-table"><thead><tr><th>参数</th><th>基线</th><th>当前</th></tr></thead><tbody>{specs.filter(s => showUnchanged || s.changed).map(row => <tr className={row.changed ? 'changed' : ''} key={row.key}><td>{row.label}</td><td>{row.baseline}</td><td>{row.current}</td></tr>)}{!showUnchanged && !specs.some(s => s.changed) && <tr><td colSpan={3}>已保存的规范字段相同。</td></tr>}</tbody></table> : <p className="ec-muted-line">至少一项运行尚无已保存的规范。</p>}<div className="ec-diff-subhead"><h3>指标差异 <span>当前 − 基线 / dB</span></h3></div>{metrics.length ? <table className="ec-data-table ec-diff-table"><thead><tr><th>宽度 / 指标</th><th>基线</th><th>当前</th><th>差值</th></tr></thead><tbody>{metrics.flatMap(row => ([['er_min_db', '名义对比度'], ['er_change_max_db', '最大变化'], ['il_max_db', '名义 IL']] as const).map(([key, label]) => <tr key={`${row.widthUm}-${key}`}><td><strong>{fmt(row.widthUm)} μm</strong> · {label}</td><td>{fmt(row.baseline?.[key], key === 'il_max_db' ? 3 : 2)}</td><td>{fmt(row.current?.[key], key === 'il_max_db' ? 3 : 2)}</td><td className={row.deltas ? '' : 'ec-muted-cell'}>{row.deltas ? signed(row.deltas[key], key === 'il_max_db' ? 3 : 2) : row.current && row.baseline ? '未配对' : '缺少候选'}</td></tr>))}</tbody></table> : <p className="ec-muted-line">等待两次运行返回真实指标。</p>}</div>;
}

function Observations({ run, selectedWidths, onIterate, busy }: { run?: Run; selectedWidths: number[]; onIterate: (request: string) => void; busy?: boolean }) {
  const observations = numericalObservations(run, selectedWidths);
  if (!observations.length) return <div className="ec-empty-row"><Info size={18} /><span>没有可用于数值观察的结果与目标。当前视图不会推测物理机理。</span></div>;
  return <div className="ec-observations">{observations.map(observation => <div className={`ec-observation ${observation.tone}`} key={observation.id}><span className="ec-observation-icon">{observation.tone === 'warning' ? <TriangleAlert size={15} /> : observation.tone === 'good' ? <Check size={15} /> : <Activity size={15} />}</span><div><h3>{observation.title}</h3><p>{observation.detail}</p></div>{observation.request && <button type="button" className="ec-text-button" onClick={() => onIterate(observation.request!)} disabled={busy}>请求复核计划 <ArrowRight size={13} /></button>}</div>)}</div>;
}

function GeometryView({ run, onSpectra, onExport, busy }: { run?: Run; onSpectra: () => void; onExport: () => void; busy?: boolean }) {
  if (!run?.spec) return <EmptyData icon={Network} title="等待结构规范" detail="实验计划生成后，这里展示已保存的尺寸与源工程关联。当前没有可据以绘制版图的空间几何数据。" />;
  const spec = run.spec;
  const dimensions = [
    ['名义干涉臂宽度', `${(Array.isArray(spec.widths_um) ? spec.widths_um : []).join(' / ')} μm`], ['两臂长度', `${spec.arm_length_um} μm`], ['单臂工艺偏差', `±${spec.width_error_nm} nm`], ['输入模式（计划）', asText(spec.input_mode)], ['波长范围', `${spec.wavelength_nm?.start}–${spec.wavelength_nm?.stop} nm`], ['波长采样', `${spec.wavelength_nm?.points} 点`], ['驱动策略', asText(spec.drive_policy)], ['计划工况', `${spec.max_trials} = ${(Array.isArray(spec.widths_um) ? spec.widths_um : []).length} 个宽度 × 3 个角点`],
  ];
  const source = asText(spec.source_asset_id) || asText(run.source_asset_id);
  const v1Assumptions = stringItems(spec.assumptions);
  return <div className="ec-secondary-view"><div className="ec-spec-heading"><Layers3 size={18} /><div><h3>{asText(spec.template)}</h3><p>SPEC v{asText(spec.version)} · 已保存的规范</p></div><span className="ec-state-tag">尺寸已记录</span></div><dl className="ec-dimensions">{dimensions.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl><section className="ec-evidence-gap"><Network size={28} /><h3>来源与计算口径</h3><p>单态工作流只计算 P₃ 对 P₄ 的功率对比度，不是跨状态的同口消光比。目标口插损为 −10 log₁₀(P₃)。{source ? '已关联源工程，但当前结果协议没有返回对象坐标、截面轮廓或求解网格。' : '当前计划没有关联源工程，仅有参数化实验规范。'}</p><dl><div><dt>源文件 ID</dt><dd>{source || '未关联'}</dd></div><div><dt>结构 / 网格</dt><dd>无几何数组 · 无网格统计</dd></div></dl><div className="ec-evidence-actions"><button type="button" className="ec-outline-button" onClick={onSpectra}>返回光谱 <ArrowRight size={14} /></button><button type="button" className="ec-text-button" disabled={busy} onClick={onExport}><Download size={14} />导出实验记录</button></div></section>{!!v1Assumptions.length && <section className="ec-spec-assumptions"><h3>计划中记录的假设</h3><ul>{v1Assumptions.map((assumption, index) => <li key={index}>{assumption}</li>)}</ul></section>}</div>;
}

function FieldsView({ run, onSpectra, onExport, busy }: { run?: Run; onSpectra: () => void; onExport: () => void; busy?: boolean }) {
  return <div className="ec-field-view"><div className="ec-field-state"><ScanLine size={34} /><span className="ec-state-tag">FIELD DATA · 未提供</span><h3>本次结果没有模式或场分布数据</h3><p>现有结果协议仅返回光谱与标量指标。没有 E / H 场数组、空间坐标或本征模式场切片，因此这里不绘制示意场图。</p>{run?.spec && !isSpecV2(run.spec) && <div className="ec-field-input"><span>计划输入模式</span><strong>{asText(run.spec.input_mode)}</strong><span>不等于已验证模式纯度</span></div>}<div className="ec-field-requirements"><h4>接入后需要保留的证据</h4><span>场分量与坐标单位</span><span>模式编号与归一化</span><span>波长、截面与源运行</span><span>网格与收敛记录</span></div><div className="ec-evidence-actions"><button type="button" className="ec-outline-button" onClick={onSpectra}>返回光谱 <ArrowRight size={14} /></button><button type="button" className="ec-text-button" disabled={!run || busy} onClick={onExport}><Download size={14} />导出实验记录</button></div></div></div>;
}

function MatrixView({ run, selectedWidths, onInspect }: { run?: Run; selectedWidths: number[]; onInspect: (width: number, corner: number) => void }) {
  const rows = parameterMatrix(run);
  if (!rows.length) return <EmptyData icon={Table2} title="等待参数矩阵" detail="已保存的实验规范将决定每个宽度及其三个工艺角点；返回数据会独立标记。" />;
  return <div className="ec-matrix-view"><div className="ec-matrix-summary"><span><strong>{run!.spec!.widths_um.length}</strong> 个名义宽度</span><span><strong>3</strong> 个角点 / 宽度</span><span><strong>{rows.filter(r => r.returned).length} / {rows.length}</strong> 组光谱已返回</span></div><div className="ec-matrix-scroll"><table className="ec-data-table"><thead><tr><th>宽度 <small>(μm)</small></th><th>单臂偏差 <small>(nm)</small></th><th>采样点</th><th>最低对比度 <small>(dB)</small></th><th>最大插损 <small>(dB)</small></th><th>结果</th><th>操作</th></tr></thead><tbody>{rows.map(row => <tr key={`${row.widthUm}-${row.cornerNm}`} className={selectedWidths.includes(row.widthUm) ? 'selected' : ''}><td><strong>{fmt(row.widthUm)}</strong></td><td>{row.cornerNm === 0 ? '0 · 名义' : signed(row.cornerNm, 0)}</td><td>{row.status === 'missing' ? '—' : `${row.validSamples} / ${run!.spec!.wavelength_nm.points}`}</td><td>{fmt(row.minER)}</td><td>{fmt(row.maxIL, 3)}</td><td><span title={row.reason} className={`ec-target-state ${row.returned ? 'pass' : ''}`}>{row.returned ? '已核验' : row.status === 'invalid' ? '不完整 / 无效' : '无数据'}</span></td><td><button type="button" className="ec-text-button" disabled={!row.returned} onClick={() => onInspect(row.widthUm, row.cornerNm)}>查看 <ArrowRight size={12} /></button></td></tr>)}</tbody></table></div><p className="ec-table-footnote">矩阵展示每个角点自身的光谱极值；候选目标表的对比度与插损只使用名义角点，两者口径不同。</p></div>;
}

function EmptyData({ icon: Icon, title, detail }: { icon: typeof Waves; title: string; detail: string }) {
  return <div className="ec-empty-data"><Icon size={30} strokeWidth={1.4} /><h3>{title}</h3><p>{detail}</p></div>;
}

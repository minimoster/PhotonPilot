"""Shared helpers for v2 passive optical engine adapters (FDE, EME, varFDTD, FDTD)."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from ..device_packs import (
    SOLVER_REGIONS,
    approved_mappings_for,
    build_passive_project,
    diagnose_metrics,
    get_pack,
    ports_for_pack,
)
from ..guardrails import backend_key, convert_unit, target_param_unit
from ..physics_gates_v2 import effective_tier, expected_provenance_status, tier_cost
from .runner import number
from .session import ENGINES, session
from .sparam import write_sparam

_POWER_FLOOR = 1e-12
_DEC_PREC = 70
_POWER_FLOOR_DEC = Decimal("1e-12")
_SIX_PLACES = Decimal("0.000001")


def wavelength_grid(spec: dict[str, Any]) -> list[float]:
    wl = spec.get("wavelength_nm")
    if not isinstance(wl, dict):
        raise ValueError("Optical passive engine requires wavelength_nm")
    start = float(number(wl["start"]))
    stop = float(number(wl["stop"]))
    points = wl["points"]
    if type(points) is not int or not 1 <= points <= 10001:
        raise ValueError("Invalid wavelength points")
    if start <= 0 or stop < start or (points == 1) != (start == stop):
        raise ValueError("Invalid wavelength grid")
    if points == 1:
        return [start]
    return [start + (stop - start) * i / (points - 1) for i in range(points)]


def resolve_trial_tuples(spec: dict[str, Any]) -> tuple[list[tuple[str, str, dict[str, float]]], dict[str, dict[str, float]]]:
    """Validate v2 parameter/candidate/corner tuples and return resolved values per trial."""
    if spec.get("version") != "2.0" or spec.get("template") != "universal-lumerical-v2":
        raise ValueError("Invalid v2 plan")
    params = spec["parameters"]
    candidates = spec["candidates"]
    corners = spec["corners"]
    for rows, field, limit in ((params, "name", 16), (candidates, "id", 64), (corners, "id", 9)):
        ids = {r[field] for r in rows}
        if not 1 <= len(ids) == len(rows) <= limit or not all(isinstance(i, str) and i.strip() for i in ids):
            raise ValueError("Invalid or duplicate trial identifiers")
    if "nominal" not in {c["id"] for c in corners} or spec.get("max_trials") != len(candidates) * len(corners):
        raise ValueError("Invalid trial count or missing nominal corner")

    param_names = {p["name"] for p in params}
    tuples: list[tuple[str, str, dict[str, float]]] = []
    nominals: dict[str, dict[str, float]] = {}
    for cand in candidates:
        vals = cand["values"]
        if set(vals) != param_names:
            raise ValueError("Invalid parameter tuple")
        for corner in corners:
            offsets = corner["offsets"]
            if set(offsets) - param_names:
                raise ValueError("Unknown corner offset parameter")
            resolved: dict[str, float] = {}
            for p in params:
                name = p["name"]
                delta = float(number(offsets.get(name, 0.0)))
                if delta != 0.0 and corner["id"] == "nominal":
                    raise ValueError("Invalid nominal offset")
                val = float(number(number(vals[name]) + delta))
                if "bounds" in p and p["bounds"] is not None:
                    lo, hi = p["bounds"]
                    if not float(number(lo)) <= val <= float(number(hi)):
                        raise ValueError(f"Parameter {name} outside bounds")
                target_name, target_unit = target_param_unit(spec, name, p["unit"])
                resolved[target_name] = convert_unit(val, p["unit"], target_unit)
            tuples.append((cand["id"], corner["id"], resolved))
            if corner["id"] == "nominal":
                nominals[cand["id"]] = resolved
    return tuples, nominals


def resolve_approved_mapping(spec: dict[str, Any], approved: dict[str, tuple[str, str, str]] | None = None) -> dict[str, tuple[str, str, str]]:
    """Return operator-approved (target_object, property, unit) map for native runs."""
    if approved is not None:
        return dict(approved)
    src = spec["project_source"]
    if src["mode"] == "parameterized_builder":
        return approved_mappings_for(spec["device_pack"])
    # Uploaded asset requires an explicit reviewed mapping file.
    mapping_path = os.environ.get("LUMERICAL_MAPPING_FILE")
    if not mapping_path:
        raise ValueError("Native uploaded_asset runs require LUMERICAL_MAPPING_FILE or explicit approved mapping")
    data = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    raw = data.get("approved_parameters")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("LUMERICAL_MAPPING_FILE must define non-empty approved_parameters")
    out: dict[str, tuple[str, str, str]] = {}
    for name, entry in raw.items():
        if isinstance(entry, (list, tuple)) and len(entry) == 3 and all(isinstance(x, str) and x.strip() for x in entry):
            out[name] = (entry[0], entry[1], entry[2])
        elif isinstance(entry, dict) and all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("target_object", "property", "unit")):
            out[name] = (entry["target_object"], entry["property"], entry["unit"])
        else:
            raise ValueError(f"Malformed approved parameter mapping for {name}")
    return out


def prepare_native_project(spec: dict[str, Any], source: Path | None, work_dir: Path, api: Any = None) -> tuple[Path, str]:
    """Return (project_path, solver_region_name) for a native Lumerical run."""
    engine = spec["engine"]
    host = ENGINES[engine]
    region = SOLVER_REGIONS[engine]
    src = spec["project_source"]
    if src["mode"] == "parameterized_builder":
        with session(host, api=api, edit=False) as app:
            project_path = build_passive_project(app, spec, work_dir)
        return project_path, region
    if source is None or not Path(source).is_file():
        raise ValueError("Uploaded native project source file is missing")
    return Path(source), region


def prepare_trial_project(
    app: Any,
    project_path: Path | None,
    work_dir: Path | None,
    trial_index: int,
    cid: str,
    kid: str,
) -> Path | None:
    """Save an isolated per-trial project file so each trial writes its own *_p0.log."""
    if project_path is None or work_dir is None:
        return project_path
    trials_dir = Path(work_dir) / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)
    trial_tag = hashlib.sha256(json.dumps([cid, kid], separators=(",", ":")).encode("utf-8")).hexdigest()[:12]
    trial_path = trials_dir / f"{project_path.stem}_t{trial_index:03d}_{trial_tag}{project_path.suffix}"
    if callable(getattr(app, "save", None)):
        app.save(str(trial_path))
        return trial_path
    return project_path


def clear_stale_p0_log(project_path: Path | None) -> Path | None:
    """Remove any existing *_p0.log before run(); fail closed on PermissionError/OSError."""
    if project_path is None:
        return None
    log_path = project_path.parent / f"{project_path.stem}_p0.log"
    if log_path.exists():
        log_path.unlink()
    return log_path


def parse_fdtd_status_code(raw: Any, region: str) -> int:
    """Strictly parse a Lumerical FDTD/varFDTD scalar integer status code in {0, 1, 2, 3}."""
    val = raw
    if hasattr(val, "tolist"):
        val = val.tolist()
    while isinstance(val, (list, tuple)):
        if len(val) != 1:
            raise ValueError(f"{region} returned invalid non-scalar solver status {raw!r}")
        val = val[0]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{region} returned invalid solver status {raw!r}")
    fval = float(val)
    if not math.isfinite(fval) or not fval.is_integer():
        raise ValueError(f"{region} returned non-integer solver status {raw!r}")
    code = int(fval)
    if code not in (0, 1, 2, 3):
        raise ValueError(f"{region} returned unexpected solver status code {code}")
    return code


def _flatten_axis(raw: Any) -> list[Any]:
    if hasattr(raw, "ravel"):
        return raw.ravel().tolist()
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        return [raw]
    return [v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v for v in raw]


def validate_wavelength_axis(
    dataset: dict[str, Any],
    wavelengths_nm: list[float],
    label: str,
    *,
    require_axis: bool,
    default_wavelength_unit: str | None = "m",
) -> list[int] | None:
    """Validate wavelength/frequency axis units, cross-axis consistency, and grid match.

    Returns index order sorting samples into ascending wavelengths_nm.
    """
    scales = {"m": 1e9, "um": 1e3, "nm": 1.0}
    c_m_s = 299792458.0
    axes_nm: list[list[float]] = []
    keys = (
        ("wavelength_nm", "nm"),
        ("wavelength_um", "um"),
        ("wavelength_m", "m"),
        ("lambda", "m"),
        ("wavelength", default_wavelength_unit),
    )
    for key, default in keys:
        if key not in dataset:
            continue
        unit_raw = dataset.get("wavelength_unit", default)
        if unit_raw is None:
            raise ValueError(f"{label}: invalid wavelength unit")
        unit = str(unit_raw).replace("\u00b5", "u").replace("\u03bc", "u")
        if unit not in scales or (key.startswith("wavelength_") and unit != default):
            raise ValueError(f"{label}: invalid wavelength unit")
        axis = _flatten_axis(dataset[key])
        if len(axis) != len(wavelengths_nm):
            raise ValueError(f"{label}: wavelength grid mismatch")
        axis_nm = [float(x) * scales[unit] for x in axis]
        if not all(math.isfinite(x) and x > 0.0 for x in axis_nm):
            raise ValueError(f"{label}: wavelength grid mismatch")
        axes_nm.append(axis_nm)

    if "f" in dataset:
        freq_axis = _flatten_axis(dataset["f"])
        if len(freq_axis) != len(wavelengths_nm):
            raise ValueError(f"{label}: wavelength grid mismatch")
        freq_vals = [float(x) for x in freq_axis]
        if not all(math.isfinite(x) and x > 0.0 for x in freq_vals):
            raise ValueError(f"{label}: invalid frequency axis")
        axes_nm.append([(c_m_s / x) * 1e9 for x in freq_vals])

    if not axes_nm:
        if require_axis:
            raise ValueError(f"{label}: missing wavelength axis")
        return None

    # Every wavelength/frequency axis present in the same dataset must agree index-for-index before sorting.
    ref_nm = axes_nm[0]
    for other_nm in axes_nm[1:]:
        if any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6) for a, b in zip(ref_nm, other_nm)):
            raise ValueError(f"{label}: contradictory wavelength axes")

    if len(ref_nm) > 1 and ref_nm[0] > ref_nm[-1]:
        order = sorted(range(len(ref_nm)), key=lambda i: ref_nm[i])
        sorted_nm = [ref_nm[i] for i in order]
    else:
        order = list(range(len(ref_nm)))
        sorted_nm = ref_nm
    if any(not math.isclose(obs, req, rel_tol=1e-9, abs_tol=1e-6) for obs, req in zip(sorted_nm, wavelengths_nm)):
        raise ValueError(f"{label}: wavelength grid mismatch")
    return order


def load_upstream_artifacts(
    spec: dict[str, Any],
    work_dir: Path | None = None,
    upstream_files: dict[str, Path] | None = None,
) -> list[dict[str, Any]]:
    """Resolve and SHA-256-verify authorized upstream_artifacts declared on Spec v2.0."""
    declared = spec.get("upstream_artifacts") or []
    if not declared:
        return []

    manifest_by_id: dict[str, Path] = {}
    if work_dir is not None:
        manifest_path = Path(work_dir) / "upstream" / "manifest.json"
        if manifest_path.is_file():
            entries = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("asset_id") and entry.get("path"):
                        manifest_by_id[str(entry["asset_id"])] = Path(str(entry["path"]))

    resolved: list[dict[str, Any]] = []
    for ref in declared:
        asset_id = str(ref["asset_id"])
        role = str(ref["role"])
        expected_sha = str(ref.get("sha256") or "").lower()
        local_path: Path | None = None
        if upstream_files:
            if asset_id in upstream_files:
                local_path = Path(upstream_files[asset_id])
            elif role in upstream_files:
                local_path = Path(upstream_files[role])
        if local_path is None:
            local_path = manifest_by_id.get(asset_id)
        if local_path is None and work_dir is not None:
            ext = {"temperature_map": ".mat", "sparam_compact_model": ".sparam", "project_manifest": ".json"}.get(role, "")
            candidate = Path(work_dir) / "upstream" / f"{asset_id}{ext}"
            if candidate.is_file():
                local_path = candidate
        if local_path is None or not local_path.is_file():
            raise ValueError(f"Authorized upstream artifact '{asset_id}' (role='{role}') is missing on worker disk")
        actual_sha = hashlib.sha256(local_path.read_bytes()).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Upstream artifact '{asset_id}' SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        resolved.append({
            "role": role,
            "asset_id": asset_id,
            "sha256": actual_sha,
            "path": local_path,
        })
    return resolved


def _port_power(outputs: dict[str, list[float]], port: str) -> float:
    if port not in outputs:
        return _POWER_FLOOR
    re_v, im_v = outputs[port]
    return max(_POWER_FLOOR, float(re_v) * float(re_v) + float(im_v) * float(im_v))


def _port_power_dec(outputs: dict[str, list[float]], port: str) -> Decimal:
    if port not in outputs:
        return _POWER_FLOOR_DEC
    re_v, im_v = outputs[port]
    # Caller holds the 70-digit context for the whole spectrum.
    dr = Decimal.from_float(float(re_v))
    di = Decimal.from_float(float(im_v))
    p = dr * dr + di * di
    return p if p > _POWER_FLOOR_DEC else _POWER_FLOOR_DEC


def _round_db_dec(value: Decimal, scale: int) -> float:
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        rounded = (Decimal(scale) * value.log10()).quantize(_SIX_PLACES, rounding=ROUND_HALF_EVEN)
        out = float(rounded)
        return 0.0 if out == 0.0 else out


def _contiguous_bandwidth_nm(wls: list[float], db_vals: list[float], drop_db: float) -> float:
    if len(wls) < 2:
        return 0.0
    peak_idx = max(range(len(db_vals)), key=lambda i: db_vals[i])
    cutoff = db_vals[peak_idx] - drop_db
    lo = peak_idx
    while lo > 0 and db_vals[lo - 1] >= cutoff:
        lo -= 1
    hi = peak_idx
    while hi + 1 < len(db_vals) and db_vals[hi + 1] >= cutoff:
        hi += 1
    return max(0.0, float(wls[hi] - wls[lo]))


def _compute_spectral_metrics(
    pack_id: str,
    ports: list[str],
    s_by_wl: list[tuple[float, dict[str, list[float]]]],
    *,
    nominal_s_by_wl: list[tuple[float, dict[str, list[float]]]] | None = None,
    band_nm: list[float] | None = None,
    port_in: str | None = None,
    port_out: str | None = None,
    builder_id: str | None = None,
) -> dict[str, float]:
    if not s_by_wl:
        return {}
    pack = get_pack(pack_id)
    filtered = [
        (wl, out) for wl, out in s_by_wl
        if band_nm is None or (band_nm[0] - 1e-9 <= wl <= band_nm[1] + 1e-9)
    ]
    if not filtered:
        if builder_id == "mmi_2x2":
            raise ValueError("No MMI samples in approved band")
        filtered = list(s_by_wl)
    wls = [wl for wl, _ in filtered]
    p_in = port_in or ports[0]

    # Signal, drop, and crosstalk port defaults per pack
    signals = dict(pack.signal_ports_by_builder).get(builder_id or "")
    if signals:
        if any(not set(signals).issubset(out) for _, out in filtered):
            raise ValueError("Incomplete builder signal port evidence")
        sig_ports = list(signals)
    else:
        sig_ports = [port_out] if port_out else [p for p in pack.signal_ports if p in filtered[0][1]]
    if not sig_ports:
        sig_ports = [p for p in ports if p != p_in and p in filtered[0][1]][:1] or [p_in]
    drop_ports = [p for p in pack.drop_ports if p in filtered[0][1]]
    xtalk_ports = [p for p in pack.xtalk_ports if p in filtered[0][1]]

    # Primary signal transmission (use first signal port for per-port IL / BW)
    primary_out = port_out or sig_ports[0]
    if builder_id == "mmi_2x2" and any(primary_out not in out for _, out in filtered):
        raise ValueError(f"Unknown MMI output port '{primary_out}'")
    p_sig_list = [_port_power(out, primary_out) for _, out in filtered]
    refl_list = [_port_power(out, p_in) for _, out in filtered]
    rl_min_db = min(-10.0 * math.log10(r) for r in refl_list)

    # Stream exact extrema without retaining per-wavelength Decimals.
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        if len(sig_ports) >= 2:
            first, second = sig_ports[:2]
            min_sig_p = None
            max_ratio = Decimal(1)
            for _, out in filtered:
                p0 = _port_power_dec(out, first)
                p1 = _port_power_dec(out, second)
                if primary_out == first:
                    power = p0
                elif primary_out == second:
                    power = p1
                else:
                    power = _port_power_dec(out, primary_out)
                if min_sig_p is None or power < min_sig_p:
                    min_sig_p = power
                ratio = (p0 / p1) if p0 >= p1 else (p1 / p0)
                if ratio > max_ratio:
                    max_ratio = ratio
            imbalance_max_db = _round_db_dec(max_ratio, 10)
        else:
            min_sig_p = min(_port_power_dec(out, primary_out) for _, out in filtered)
            imbalance_max_db = 0.0
        il_max_db = _round_db_dec(min_sig_p, -10)

    # Extinction ratio
    if pack_id == "bragg_grating":
        # Reflection-to-transmission stopband contrast at peak reflection
        er_series = [10.0 * math.log10(r / p) for r, p in zip(refl_list, p_sig_list)]
        er_min_db = max(er_series)  # Peak Bragg rejection depth
    elif drop_ports:
        er_series = [
            10.0 * math.log10(_port_power(out, primary_out) / _port_power(out, drop_ports[0]))
            for _, out in filtered
        ]
        er_min_db = min(er_series)
    else:
        er_series = [10.0 * math.log10(p / r) for p, r in zip(p_sig_list, refl_list)]
        er_min_db = min(er_series)

    bw_power = refl_list if pack_id == "bragg_grating" else p_sig_list
    bw_curve = [10.0 * math.log10(p) for p in bw_power]

    # Paired-wavelength ER change against nominal corner
    er_change_max_db = 0.0
    if nominal_s_by_wl:
        nom_map = {round(wl, 6): out for wl, out in nominal_s_by_wl}
        for (wl, _), er_val in zip(filtered, er_series):
            nom_out = nom_map.get(round(wl, 6))
            if nom_out is None:
                continue
            if pack_id == "bragg_grating":
                nom_er = 10.0 * math.log10(_port_power(nom_out, p_in) / _port_power(nom_out, primary_out))
            elif drop_ports:
                nom_er = 10.0 * math.log10(_port_power(nom_out, primary_out) / _port_power(nom_out, drop_ports[0]))
            else:
                nom_er = 10.0 * math.log10(_port_power(nom_out, primary_out) / _port_power(nom_out, p_in))
            er_change_max_db = max(er_change_max_db, abs(er_val - nom_er))

    # Crosstalk
    if xtalk_ports:
        crosstalk_max_db = max(10.0 * math.log10(_port_power(out, xp)) for _, out in filtered for xp in xtalk_ports)
    else:
        crosstalk_max_db = max(10.0 * math.log10(r) for r in refl_list)

    bw_1db = _contiguous_bandwidth_nm(wls, bw_curve, 1.0)
    bw_3db = _contiguous_bandwidth_nm(wls, bw_curve, 3.0)
    peak_idx = max(range(len(bw_curve)), key=lambda i: bw_curve[i])
    target_wl = 0.5 * (band_nm[0] + band_nm[1]) if band_nm else 0.5 * (wls[0] + wls[-1])
    center_err = abs(wls[peak_idx] - target_wl)

    return {
        "IL_max_db": il_max_db,
        "ER_min_db": round(er_min_db, 6),
        "ER_change_max_db": round(er_change_max_db, 6),
        "imbalance_max_db": imbalance_max_db,
        "return_loss_min_db": round(rl_min_db, 6),
        "crosstalk_max_db": round(crosstalk_max_db, 6),
        "bandwidth_1db_nm": round(bw_1db, 6),
        "bandwidth_3db_nm": round(bw_3db, 6),
        "center_wavelength_error_nm": round(center_err, 6),
    }


_METRIC_ALIASES = {
    "il_db": "IL_max_db",
    "il_max_db": "IL_max_db",
    "er_db": "ER_min_db",
    "er_min_db": "ER_min_db",
    "er_change_max_db": "ER_change_max_db",
}

_MMI_PORT_OUT_METRICS = frozenset({"modal_IL_max_db", "IL_max_db", "il_db", "il_max_db"})
_NATIVE_T_METRICS = frozenset({
    "imbalance_max_db",
    "native_T_IM_max_db",
    "native_T_EL_max_db",
})
_NATIVE_MMI_METRICS = _MMI_PORT_OUT_METRICS | _NATIVE_T_METRICS | {"modal_imbalance_max_db"}


def goal_scope_key(goal: dict[str, Any], *, is_native_mmi: bool) -> tuple:
    band = tuple(float(x) for x in goal["band_nm"]) if goal.get("band_nm") else None
    metric = goal["metric"]
    if is_native_mmi and metric in _NATIVE_MMI_METRICS:
        out = (goal.get("port_out") or "p3") if metric in _MMI_PORT_OUT_METRICS else ""
        return (out, band)
    return (goal.get("port_in") or "", goal.get("port_out") or "", band)


def native_mmi(spec):
    return (spec.get("engine") == "fdtd" and spec.get("execution_mode") == "lumerical"
            and spec["device_pack"] == "mmi_splitter"
            and spec["project_source"].get("builder_id") == "mmi_2x2")


def mmi_column(spec):
    inputs = {g["port_in"] for g in spec["goals_v2"] if g.get("port_in")}
    if len(inputs) > 1 or not inputs <= {"p1", "p2"}:
        raise ValueError("Conflicting MMI input columns")
    source = next(iter(inputs), "p1")
    modes = {m["port_id"]: m["mode_index"] for m in spec.get("port_mappings") or []}
    ports = ports_for_pack("mmi_splitter", "mmi_2x2")
    if modes and (set(modes) != set(ports) or len(spec["port_mappings"]) != len(ports)):
        raise ValueError("Unverified MMI port roles")
    return source, modes or dict.fromkeys(ports, 1)


def _mmi_metrics(metrics, data, spec, band=None, *, include_native_t=True):
    source, modes = mmi_column(spec)
    if data.get("port_in") != source or data.get("mode_indices") != modes:
        raise ValueError("Unverified MMI excitation or modes")
    metrics["modal_imbalance_max_db"] = metrics.pop("imbalance_max_db")
    metrics["modal_IL_max_db"] = metrics["IL_max_db"]
    # The full trial already validates all T rows. Only T goals need strict band coverage.
    if not include_native_t:
        return
    samples = data.get("native_t")
    if samples is None:
        return
    if len(samples) != len(data["s_by_wl"]):
        raise ValueError("Incomplete native T")
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        min_sum: Decimal | None = None
        max_ratio = Decimal(1)
        for (wl, _), row in zip(data["s_by_wl"], samples):
            if set(row) != {"p3", "p4"} or not all(math.isfinite(v) and v > 0 for v in row.values()):
                raise ValueError("Invalid native T")
            if band and not band[0] <= wl <= band[1]:
                continue
            da = Decimal.from_float(float(row["p3"]))
            db = Decimal.from_float(float(row["p4"]))
            total = da + db
            if min_sum is None or total < min_sum:
                min_sum = total
            ratio = (da / db) if da >= db else (db / da)
            if ratio > max_ratio:
                max_ratio = ratio
    if min_sum is None:
        raise ValueError("No native T in band")
    metrics["native_T_EL_max_db"] = _round_db_dec(min_sum, -10)
    metrics["native_T_IM_max_db"] = metrics["imbalance_max_db"] = _round_db_dec(max_ratio, 10)


def compute_trial_metrics_and_verdicts(
    spec: dict[str, Any],
    trial_data: dict[str, Any],
    nominal_trial_data: dict[str, Any] | None = None,
) -> tuple[dict[str, float], dict[str, bool], bool]:
    """Compute metrics_map, goal_verdicts, and numeric_passes for one (candidate, corner)."""
    pack_id = spec["device_pack"]
    if (spec["project_source"].get("builder_id") == "mmi_2x2" and not native_mmi(spec)
            and any(g.get("port_in", "p1") != "p1" for g in spec["goals_v2"])):
        raise ValueError("Unverified MMI input column")
    ports = trial_data.get("ports") or list(ports_for_pack(pack_id, spec["project_source"].get("builder_id"), spec.get("port_mappings")))
    base_metrics: dict[str, float] = {}
    base_metrics.update(trial_data.get("fde_metrics") or {})

    s_by_wl = trial_data.get("s_by_wl") or []
    builder_id = spec["project_source"].get("builder_id")
    nom_s = (nominal_trial_data or {}).get("s_by_wl")
    is_native_mmi = native_mmi(spec)
    source = trial_data.get("port_in") if is_native_mmi else None
    if s_by_wl:
        base_metrics.update(_compute_spectral_metrics(
            pack_id, ports, s_by_wl, nominal_s_by_wl=nom_s, builder_id=builder_id, port_in=source))
        if is_native_mmi:
            _mmi_metrics(base_metrics, trial_data, spec)
    elif spec.get("solver_backend") != "l1_femwell":
        # FDE-only fallback if a goal asks for IL/bend loss from propagation loss
        loss_cm = base_metrics.get("loss_db_cm", 0.0)
        base_metrics.setdefault("IL_max_db", round(loss_cm * 0.002 + base_metrics.get("bend_loss_db", 0.0), 6))

    # Evaluate each goal independently from base_metrics so scoped goals never overwrite one another.
    metrics_map = dict(base_metrics)
    seen_scopes: dict[str, set[tuple]] = {}
    scoped_values: dict[str, float] = {}
    goal_verdicts: dict[str, bool] = {}
    all_pass = True
    for g in spec["goals_v2"]:
        m_key = g["metric"]
        canonical = _METRIC_ALIASES.get(m_key, m_key)
        scope = goal_scope_key(g, is_native_mmi=is_native_mmi)
        recomputed = is_native_mmi and m_key in _NATIVE_MMI_METRICS
        scopes = seen_scopes.setdefault(m_key, set())
        if not recomputed and scopes and scope not in scopes:
            raise ValueError(f"Conflicting goal scopes for metric '{m_key}'")
        scopes.add(scope)

        if (g.get("band_nm") or g.get("port_in") or g.get("port_out")) and s_by_wl:
            band = g.get("band_nm")
            # Native 2x2 defaults to P3. Strict coverage matters for native T,
            # and center error depends on the requested midpoint even for full coverage.
            if (is_native_mmi and not trial_data.get("fde_metrics")
                    and (g.get("port_in") or source) == source
                    and (g.get("port_out") or "p3") == "p3"
                    and (band is None or (
                        band[0] + band[1] == s_by_wl[0][0] + s_by_wl[-1][0]
                        and all(band[0] <= wl <= band[1] for wl, _ in s_by_wl)
                    ))):
                scoped = base_metrics
            else:
                scoped = _compute_spectral_metrics(
                    pack_id,
                    ports,
                    s_by_wl,
                    nominal_s_by_wl=nom_s,
                    builder_id=builder_id,
                    band_nm=g.get("band_nm"),
                    port_in=g.get("port_in") or source,
                    port_out=g.get("port_out"),
                )
                if is_native_mmi:
                    _mmi_metrics(scoped, trial_data, spec, band, include_native_t=canonical in _NATIVE_T_METRICS)
            if canonical not in scoped:
                raise ValueError(f"Metric '{m_key}' required by goal '{g['id']}' was not produced by engine '{spec['engine']}'")
            val = float(scoped[canonical])
        elif m_key in base_metrics:
            val = float(base_metrics[m_key])
        elif canonical in base_metrics:
            val = float(base_metrics[canonical])
        else:
            raise ValueError(f"Metric '{m_key}' required by goal '{g['id']}' was not produced by engine '{spec['engine']}'")

        scoped_values[m_key] = val
        thr = float(g["threshold"])
        passed = (val <= thr) if g["comparator"] == "lte" else (val >= thr)
        goal_verdicts[g["id"]] = passed
        all_pass = all_pass and passed

    for m_key, scopes in seen_scopes.items():
        canonical = _METRIC_ALIASES.get(m_key, m_key)
        if len(scopes) == 1:
            metrics_map[m_key] = scoped_values[m_key]
        elif m_key in base_metrics:
            metrics_map[m_key] = float(base_metrics[m_key])
        elif canonical in base_metrics:
            metrics_map[m_key] = float(base_metrics[canonical])

    return metrics_map, goal_verdicts, all_pass


def build_v2_result(
    spec: dict[str, Any],
    *,
    solver_adapter: str,
    trial_outputs: list[tuple[str, str, dict[str, Any]]],
    assumptions: list[str],
    work_dir: Path | None = None,
    emit_sparam: bool = True,
) -> dict[str, Any]:
    """Assemble a schema-compliant v2 Result dictionary and optionally write .sparam."""
    provenance, validation_status = expected_provenance_status(spec)
    tier = effective_tier(spec)
    unit_cost = tier_cost(tier)
    pack_id = spec["device_pack"]

    nominal_map = {cid: data for cid, kid, data in trial_outputs if kid == "nominal"}
    candidate_results: list[dict[str, Any]] = []
    s_matrix: list[dict[str, Any]] = []
    mode_table: list[dict[str, Any]] = []
    diagnosis: list[str] = []
    seen_diag: set[str] = set()

    worst_residual: float | None = None
    any_missing_residual = False
    any_diverged = False
    conv_status = "converged"
    all_ports: list[str] = []

    for cid, kid, data in trial_outputs:
        metrics_map, goal_verdicts, numeric_passes = compute_trial_metrics_and_verdicts(
            spec, data, nominal_map.get(cid)
        )
        candidate_results.append({
            "candidate_id": cid,
            "corner_id": kid,
            "metrics_map": metrics_map,
            "goal_verdicts": goal_verdicts,
            "loss_breakdown": dict(data.get("loss_breakdown") or {}),
            "numeric_passes": numeric_passes,
            "physics_ok": False,
            "failed_gates": [],
        })
        ports = data.get("ports") or []
        if ports and not all_ports:
            all_ports = list(ports)
        p_in = data.get("port_in") or (ports[0] if ports else "p1")
        for index, (wl, outputs) in enumerate(data.get("s_by_wl") or ()):
            s_matrix.append({
                "candidate_id": cid,
                "corner_id": kid,
                "wavelength_nm": float(wl),
                "port_in": p_in,
                "outputs": outputs,
                **({"mode_indices": data["mode_indices"]} if native_mmi(spec) else {}),
                **({"native_t": data["native_t"][index]} if "native_t" in data else {}),
            })
        if kid == "nominal" and not mode_table and data.get("mode_table"):
            mode_table = list(data["mode_table"])

        tel = data.get("solver_telemetry") or {}
        if tel.get("diverged"):
            any_diverged = True
        if tel.get("status") in ("diverged", "failed"):
            conv_status = tel["status"]
        elif tel.get("status") != "converged" and conv_status == "converged":
            conv_status = tel.get("status") or "not_converged"
        res = tel.get("residual")
        if isinstance(res, (int, float)) and not isinstance(res, bool) and math.isfinite(res):
            worst_residual = float(res) if worst_residual is None else max(worst_residual, float(res))
        else:
            any_missing_residual = True

        if kid == "nominal":
            for note in diagnose_metrics(pack_id, metrics_map):
                if note not in seen_diag:
                    seen_diag.add(note)
                    diagnosis.append(note)
            for note in data.get("extra_diagnosis") or ():
                if note not in seen_diag:
                    seen_diag.add(note)
                    diagnosis.append(note)

    if any_missing_residual and conv_status == "converged":
        conv_status = "not_converged"

    passing = sum(1 for row in candidate_results if row["numeric_passes"])
    label = (
        "Synthetic analytic-demo output only; not Lumerical or measured hardware data."
        if provenance == "analytic-demo"
        else "Open-numerical L1 output; requires convergence and native solver review."
        if provenance == "open-numerical"
        else "Native Lumerical output extracted; requires independent physical convergence review."
    )
    summary = f"{spec['engine']} ({pack_id}): {passing}/{len(candidate_results)} trials pass numeric goals. {label}"

    result: dict[str, Any] = {
        "schema_version": "2.0",
        "provenance": provenance,
        "validation_status": validation_status,
        "fidelity_tier": tier,
        "estimated_unit_cost": unit_cost,
        "solver_adapter": solver_adapter,
        "summary": summary,
        "candidate_results": candidate_results,
        "solver_telemetry": {
            "status": conv_status,
            "residual": worst_residual,
            "diverged": any_diverged,
        },
        "model_assumptions": list(assumptions),
    }
    if s_matrix:
        result["s_matrix"] = s_matrix
    if mode_table:
        result["mode_table"] = mode_table
    if diagnosis:
        result["diagnosis"] = diagnosis

    # Emit .sparam compact model artifact into work_dir/artifacts when requested and S-matrix exists.
    if emit_sparam and s_matrix and work_dir is not None:
        sparam_path = Path(work_dir) / "artifacts" / f"{pack_id}.sparam"
        write_sparam(
            sparam_path,
            s_matrix,
            ports=all_ports or list(ports_for_pack(pack_id, spec["project_source"].get("builder_id"), spec.get("port_mappings"))),
            metadata={
                "provenance": provenance,
                "backend_id": backend_key(spec)[2],
                "fidelity_tier": tier,
                "validation_status": validation_status,
                "engine": spec["engine"],
                "device_pack": pack_id,
            },
        )
    return result

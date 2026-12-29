"""Compare a fixed v2 experiment with a saved reference. Never execute the reference."""
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, floor, isfinite, log10
from pathlib import Path
import re
from time import perf_counter

from photonpilot_worker.cli import MAX_FILE, no_constant
from photonpilot_worker.device_packs import ports_for_pack
from photonpilot_worker.engines.passive_common import _compute_spectral_metrics, wavelength_grid
from photonpilot_worker.engines.sparam import parse_sparam
from photonpilot_worker.engines.thermal_map import read_thermal_mat
from photonpilot_worker.guardrails import THERMAL, backend_key, normalize_spec_for_execution, preflight_guardrails
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, is_finite, tier_cost, verify_execution_evidence
from photonpilot_worker.solvers import select

OFFLINE = "offline_reference"
LICENSED = "licensed_lumerical_l2"
L1 = "L1_fast_physics"
L2 = "L2_high_fidelity_lumerical"
CALIBRATION_MODE_LICENSED = "licensed_l2_calibration"
CALIBRATION_MODE_OPEN = "open_source_offline_check"
NEAR_ZERO_REFERENCE_THRESHOLD = 1e-3

_NUMERICAL_SETTING_KEYS = frozenset({
    "mesh_accuracy",
    "mesh_nm",
    "ppw",
    "num_modes",
    "grid_cells",
    "dx_um",
    "step_um",
    "simulation_time_fs",
    "auto_shutoff_min",
    "pml_um",
    "boundary_um",
    "boundary_condition",
})
_DB_METRICS = frozenset({
    "IL_max_db",
    "insertion_loss_db",
    "modal_excess_loss_max_db",
    "imbalance_max_db",
    "modal_IL_max_db",
    "modal_imbalance_max_db",
    "native_T_EL_max_db",
    "native_T_IM_max_db",
    "ER_min_db",
    "ER_change_max_db",
    "extinction_ratio_db",
    "return_loss_min_db",
    "crosstalk_max_db",
})
_CONTRACT_COMPARE_FIELDS = (
    "device_pack",
    "stack_id",
    "excitation_port",
    "signal_ports",
    "mode_order",
    "polarization",
    "reference_planes",
    "wavelength_grid_nm",
    "metric_formula",
)


def calibration_metadata(source):
    if source == LICENSED:
        return dict(calibration_mode=CALIBRATION_MODE_LICENSED, commercial_dependency=True)
    if source == OFFLINE:
        return dict(calibration_mode=CALIBRATION_MODE_OPEN, commercial_dependency=False)
    raise ValueError("Unknown reference source")


def _is_db_metric(metric):
    return metric in _DB_METRICS or metric.lower().endswith("_db")


def _metric_unit(metric):
    if _is_db_metric(metric):
        return "dB"
    if metric.lower().endswith("_k"):
        return "K"
    return "1"


def extract_numerical_settings(spec, result=None):
    """Separate backend-specific numerical discretization settings from physical inputs."""
    settings = spec.get("solver_settings") or {}
    out = {k: settings[k] for k in sorted(settings) if k in _NUMERICAL_SETTING_KEYS}
    engine = spec.get("engine")
    backend = (result or {}).get("backend_id") or spec.get("solver_backend")
    if backend is None:
        try:
            backend = checked_spec(spec)[2]
        except Exception:
            backend = None
    if backend == "l1_scipy_fdms":
        out.setdefault("eim_dx_um", 0.035)
        out.setdefault("eim_extent_um", 4.0)
    elif backend == "l1_scipy_fvm":
        out.setdefault("thermal_step_um", 0.25)
    elif backend == "l0_analytic" and engine == "heat":
        out.setdefault("grid_cells", "compact_2d_fvm_36x14")
    elif backend == "l2_lumerical_native":
        if engine in ("fdtd", "mode_varfdtd"):
            out.setdefault("mesh_accuracy", 2)
        elif engine == "mode_fde":
            out.setdefault("num_modes", 8)
        elif engine == "mode_eme":
            out.setdefault("num_modes", 12)
    return out


def physical_inputs(spec):
    """Extract only physical device/excitation/grid inputs, excluding dispatch and numerical mesh settings."""
    physical = {
        k: deepcopy(v)
        for k, v in spec.items()
        if k not in {"execution_mode", "solver_backend", "fidelity_tier", "max_cost_units"}
    }
    if "solver_settings" in physical and isinstance(physical["solver_settings"], dict):
        kept = {k: v for k, v in physical["solver_settings"].items() if k not in _NUMERICAL_SETTING_KEYS}
        if kept:
            physical["solver_settings"] = kept
        else:
            del physical["solver_settings"]
    return physical


def fingerprint(spec):
    """Freeze physical inputs (excluding dispatch, tier budget, and backend-specific numerical settings)."""
    return sha256(json.dumps(physical_inputs(spec), allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked_spec(spec):
    report = preflight_guardrails(spec)
    if report["status"] != "ok":
        raise ValueError(report["diagnostic"]["message"])
    return backend_key(spec)


def _observed_s_ports(result):
    samples = (result or {}).get("s_matrix") or []
    if not samples:
        return None
    port_sets = [frozenset(s.get("outputs") or {}) for s in samples]
    if len(set(port_sets)) != 1:
        raise ValueError("Inconsistent S-matrix output port set across samples")
    return sorted(port_sets[0])


def _mode_contract(spec):
    if spec["engine"] == "heat":
        return None, None
    mappings = spec.get("port_mappings") or []
    if mappings:
        modes = {m["port_id"]: int(m["mode_index"]) for m in mappings}
        unique = set(modes.values())
        if len(unique) == 1:
            order = next(iter(unique))
            return order, ("TE0" if order == 1 else f"mode_{order}")
        return modes, "multi_mode"
    return 1, "TE0"


def build_pairing_contract(spec, result=None):
    """Build the locked pairing contract (ports, mode/pol, reference planes, wavelength grid, formulas)."""
    engine = spec["engine"]
    pack_id = spec["device_pack"]
    src = spec["project_source"]
    builder = src.get("builder_id")
    stack_id = src.get("stack_id") or "soi_220nm"
    grid = [] if engine == "heat" else [round(float(w), 9) for w in wavelength_grid(spec)]
    mode_order, polarization = _mode_contract(spec)

    if engine == "mode_fde":
        has_thermal = any(a.get("role") == "temperature_map" for a in (spec.get("upstream_artifacts") or ()))
        ref_planes = {"definition": "2D_Y_normal_cross_section", "plane_y_um": 0.0}
        if has_thermal:
            ref_planes["thermal_coupling"] = "2D_XY_cross_section_mat"
        return dict(
            device_pack=pack_id,
            builder_id=builder,
            stack_id=stack_id,
            excitation_port=None,
            signal_ports=[],
            mode_order=mode_order,
            polarization=polarization,
            reference_planes=ref_planes,
            wavelength_grid_nm=grid,
            metric_formula={"neff": "Re(n_eff) of mode_index=1 (TE0) at mid-band wavelength"},
        )

    if engine == "heat":
        ambient = THERMAL["ambient_k"]
        return dict(
            device_pack=pack_id,
            builder_id=builder,
            stack_id=stack_id,
            excitation_port=None,
            signal_ports=[],
            mode_order=None,
            polarization=None,
            reference_planes={
                "definition": "2D_Y_normal_cross_section",
                "plane_y_um": 0.0,
                "bottom_sink_z_um": -4.0,
                "ambient_k": ambient,
            },
            wavelength_grid_nm=[],
            metric_formula={
                "max_t_heater_k": "max(T_K) over verified thermal domain (domain_ok=True)",
                "peak_delta_t_k": f"max_t_heater_k - {ambient} K",
            },
        )

    if pack_id == "mmi_splitter":
        ports = ports_for_pack("mmi_splitter", builder, spec.get("port_mappings"))
        if len(set(ports)) != len(ports) or set(ports) not in ({"p1", "p2", "p3"}, {"p1", "p2", "p3", "p4"}):
            raise ValueError("Ambiguous MMI port mapping")
        if builder in ("mmi_1x2", "mmi_2x2") and (builder == "mmi_2x2") != (len(ports) == 4):
            raise ValueError("MMI builder conflicts with port mapping")
        pair = ["p3", "p4"] if len(ports) == 4 else ["p2", "p3"]
        excitations = {g.get("port_in", "p1") for g in spec["goals_v2"]}
        if len(excitations) != 1:
            raise ValueError("Conflicting MMI excitation ports across goals")
        p_in = next(iter(excitations))
        if src.get("mode") == "parameterized_builder":
            y_off = 1.0 if len(ports) == 4 else 1.5
            y_map = (
                {"p1": y_off, "p2": -y_off, "p3": y_off, "p4": -y_off}
                if len(ports) == 4
                else {"p1": 0.0, "p2": y_off, "p3": -y_off}
            )
            ref_planes = {
                "definition": "access_waveguide_offset",
                "port_offset_from_body_um": 2.0,
                "y_offset_um": y_map,
            }
        else:
            ref_planes = {"definition": "uploaded_port_mappings", "ports": list(ports)}
        formulas = {}
        for goal in spec["goals_v2"]:
            if goal["metric"] != "IL_max_db" or goal.get("port_in", "p1") != "p1":
                raise ValueError("Unsupported MMI calibration metric or excitation")
            target_out = goal.get("port_out") or pair[0]
            band = goal.get("band_nm")
            scope = f" over [{band[0]}, {band[1]}] nm" if band else " over full wavelength grid"
            formulas["IL_max_db"] = f"max_wl(-10*log10(max(1e-12, |S({target_out}, {p_in}, wl)|^2))){scope}"
        formulas["modal_total_transmission_min"] = f"min_wl(sum(|S(p, {p_in}, wl)|^2 for p in {pair}))"
        formulas["modal_excess_loss_max_db"] = f"-10*log10(min_wl(sum(|S(p, {p_in}, wl)|^2 for p in {pair})))"
        formulas["passivity_gate"] = "max_wl(sum(|S(p, p_in, wl)|^2)) <= 1.002"
        return dict(
            device_pack=pack_id,
            builder_id=builder,
            stack_id=stack_id,
            excitation_port=p_in,
            signal_ports=pair,
            mode_order=mode_order,
            polarization=polarization,
            reference_planes=ref_planes,
            wavelength_grid_nm=grid,
            metric_formula=formulas,
        )

    if engine == "interconnect" and builder == "thermo_optic_mzi_switch":
        excitations = {g.get("port_in", "p1") for g in spec["goals_v2"]}
        if len(excitations) != 1:
            raise ValueError("Conflicting circuit excitation ports across goals")
        p_in = next(iter(excitations))
        explicit_outs = {g.get("port_out") for g in spec["goals_v2"] if g.get("port_out")}
        if len(explicit_outs) > 1:
            raise ValueError("Conflicting circuit output ports across goals")
        obs_ports = _observed_s_ports(result) if result is not None else None
        if explicit_outs:
            signal_ports = [next(iter(explicit_outs))]
        elif obs_ports is not None:
            if "p3" in obs_ports and "p4" in obs_ports:
                signal_ports = ["p3", "p4"]
            elif "p2" in obs_ports:
                signal_ports = ["p2"]
            else:
                signal_ports = [p for p in obs_ports if p != p_in] or list(obs_ports)
        else:
            has_sparam = any(a.get("role") == "sparam_compact_model" for a in (spec.get("upstream_artifacts") or ()))
            signal_ports = ["p2"] if (has_sparam or spec.get("execution_mode") == "lumerical") else ["p3", "p4"]
        topology = "1x2_splitter_y_branch_mzi" if signal_ports == ["p2"] else "2x2_mzi_switch"
        formulas = {}
        for goal in spec["goals_v2"]:
            metric = goal["metric"]
            if metric not in ("insertion_loss_db", "IL_max_db") or goal.get("port_in", "p1") != "p1":
                raise ValueError("No raw evidence verifier for goal")
            band = goal.get("band_nm")
            scope = f" over [{band[0]}, {band[1]}] nm" if band else " over full wavelength grid"
            if len(signal_ports) == 1:
                formulas[metric] = f"max_wl(-10*log10(max(1e-12, |S({signal_ports[0]}, {p_in}, wl)|^2))){scope}"
            else:
                formulas[metric] = f"max_wl(-10*log10(max(1e-12, max(|S(p, {p_in}, wl)|^2 for p in {signal_ports})))){scope}"
        formulas["passivity_gate"] = "max_wl(sum(|S(p, p_in, wl)|^2)) <= 1.002"
        return dict(
            device_pack=pack_id,
            builder_id=builder,
            stack_id=stack_id,
            excitation_port=p_in,
            signal_ports=signal_ports,
            mode_order=mode_order,
            polarization=polarization,
            reference_planes={
                "definition": "circuit_port_reference",
                "topology": topology,
                "input_port": p_in,
                "output_ports": list(signal_ports),
            },
            wavelength_grid_nm=grid,
            metric_formula=formulas,
        )

    raise ValueError("No raw evidence verifier for this calibration case")


def validate_pairing_contract(candidate_contract, reference_contract):
    """Fail closed when any locked pairing contract field differs between candidate and reference."""
    if not isinstance(candidate_contract, dict) or not isinstance(reference_contract, dict):
        raise ValueError("Pairing contract mismatch: contract must be a structured dict")
    mismatches = []
    for field in _CONTRACT_COMPARE_FIELDS:
        if field not in candidate_contract or field not in reference_contract:
            mismatches.append(field)
            continue
        if candidate_contract[field] != reference_contract[field]:
            mismatches.append(field)
    if mismatches:
        raise ValueError(f"Pairing contract mismatch on {', '.join(mismatches)}")


def _samples(spec, result, key, *, expected_port_in="p1"):
    samples = sorted((s for s in (result.get("s_matrix") or [])
                      if (s["candidate_id"], s["corner_id"]) == key), key=lambda s: s["wavelength_nm"])
    grid = wavelength_grid(spec)
    if len(samples) != len(grid) or any(
        s["port_in"] != expected_port_in or abs(s["wavelength_nm"] - wl) > 1e-7 for s, wl in zip(samples, grid)
    ):
        raise ValueError("Reference needs a complete matched P1 modal grid")
    return samples


def _mmi_values(spec, samples):
    builder = spec["project_source"].get("builder_id")
    ports = ports_for_pack("mmi_splitter", builder, spec.get("port_mappings"))
    if len(set(ports)) != len(ports) or set(ports) not in ({"p1", "p2", "p3"}, {"p1", "p2", "p3", "p4"}):
        raise ValueError("Ambiguous MMI port mapping")
    if any(set(s["outputs"]) != set(ports) for s in samples):
        raise ValueError("MMI outputs do not match the approved port mapping")
    pair = ("p3", "p4") if len(ports) == 4 else ("p2", "p3")
    if builder in ("mmi_1x2", "mmi_2x2") and (builder == "mmi_2x2") != (len(ports) == 4):
        raise ValueError("MMI builder conflicts with port mapping")
    spectrum = [(s["wavelength_nm"], s["outputs"]) for s in samples]
    values = {}
    for goal in spec["goals_v2"]:
        if goal["metric"] != "IL_max_db" or goal.get("port_in", "p1") != "p1":
            raise ValueError("Unsupported MMI calibration metric or excitation")
        port = goal.get("port_out") or pair[0]
        band = goal.get("band_nm")
        if port not in pair or (band and not any(band[0] <= wl <= band[1] for wl, _ in spectrum)):
            raise ValueError("Missing MMI output or sub-band evidence")
        # Reuse the worker's exact half-even rounding for the requested port and band.
        values["IL_max_db"] = _compute_spectral_metrics(
            "mmi_splitter", list(ports), spectrum, builder_id=builder,
            port_in="p1", port_out=port, band_nm=band)["IL_max_db"]
    power = min(sum(x * x for port in pair for x in outputs[port]) for _, outputs in spectrum)
    if power <= 0:
        raise ValueError("Undefined MMI excess loss")
    return values, dict(modal_total_transmission_min=power, modal_excess_loss_max_db=-10 * log10(power))


def _verified_values(spec, result, row, contract=None):
    engine = spec["engine"]
    key = row["candidate_id"], row["corner_id"]
    metrics = row["metrics_map"]
    derived = {}
    tolerance = 5.1e-7
    if engine in ("mode_fde", "heat") and spec["max_trials"] != 1:
        raise ValueError("A single mode table or thermal summary cannot verify multiple trials")
    if engine == "mode_fde":
        modes = [mode for mode in result.get("mode_table") or []
                 if isinstance(mode, dict) and mode.get("mode_index") == 1]
        if len(modes) != 1 or not is_finite(modes[0].get("neff")):
            raise ValueError("Missing or ambiguous fundamental mode evidence")
        raw = {"neff": modes[0]["neff"]}
    elif engine == "heat":
        thermal = result.get("thermal_summary") or {}
        peak = thermal.get("max_k")
        if thermal.get("domain_ok") is not True or not is_finite(peak):
            raise ValueError("Missing valid thermal extrema")
        raw = {"max_t_heater_k": peak}
        tolerance = 5.1e-5  # thermal_summary rounds to four decimal places
        derived["peak_delta_t_k"] = peak - THERMAL["ambient_k"]
    elif spec["device_pack"] == "mmi_splitter":
        raw, derived = _mmi_values(spec, _samples(spec, result, key))
    elif engine == "interconnect" and spec["project_source"].get("builder_id") == "thermo_optic_mzi_switch":
        contract = contract or build_pairing_contract(spec, result)
        samples = _samples(spec, result, key, expected_port_in=contract["excitation_port"])
        raw = {}
        for goal in spec["goals_v2"]:
            if goal["metric"] not in ("insertion_loss_db", "IL_max_db") or goal.get("port_in", "p1") != "p1":
                raise ValueError("No raw evidence verifier for goal")
            band = goal.get("band_nm")
            if band is not None:
                scoped = [s for s in samples if band[0] - 1e-9 <= s["wavelength_nm"] <= band[1] + 1e-9]
                if not scoped:
                    raise ValueError("Missing circuit sub-band evidence")
            else:
                scoped = samples
            req_out = goal.get("port_out")
            outputs = (req_out,) if req_out else tuple(contract["signal_ports"])
            if not outputs or any(not all(port in s["outputs"] for port in outputs) for s in scoped):
                raise ValueError("Missing circuit transmission evidence")
            powers = [max(sum(x * x for x in s["outputs"][port]) for port in outputs) for s in scoped]
            raw[goal["metric"]] = -10 * log10(max(1e-12, min(powers)))
    else:
        raise ValueError("No raw evidence verifier for this calibration case")
    if any(goal["metric"] not in raw for goal in spec["goals_v2"]):
        raise ValueError("No raw evidence verifier for goal")
    for name, expected in raw.items():
        if name not in metrics or abs(metrics[name] - expected) > tolerance:
            raise ValueError(f"{name} inconsistent with raw evidence")
    return {**raw, **derived}


def measurements(record, tier):
    spec, result = record["spec"], record["result"]
    engine, actual, backend = checked_spec(spec)
    if actual != tier or result.get("backend_id") != backend or result.get("fidelity_tier") != actual:
        raise ValueError("Reference tier or backend does not match the recorded solve")
    verified = verify_execution_evidence(spec, result, source_sha256=record.get("source_sha256", ""))
    if verified["physics_status"] == "physically_invalid" or result.get("physics_status") == "physically_invalid":
        raise ValueError("physically_invalid records cannot supply calibration evidence")
    if not isinstance(result.get("solver_adapter"), str) or not result["solver_adapter"].strip():
        raise ValueError("Missing solver_adapter")
    elapsed, cost = record["elapsed_s"], record.get("actual_cost")
    for value in [elapsed] + ([] if cost is None else [cost["amount"]]):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("Invalid time or cost")
    if cost is not None and (not isinstance(cost["unit"], str) or not cost["unit"].strip()):
        raise ValueError("Actual cost requires a unit")
    contract = build_pairing_contract(spec, result)
    if "pairing_contract" in record and record["pairing_contract"] is not None:
        validate_pairing_contract(record["pairing_contract"], contract)
    out = {}
    for row in result["candidate_results"]:
        key = row["candidate_id"], row["corner_id"]
        out[key] = _verified_values(spec, result, row, contract=contract)
    numerical = dict(record.get("numerical_settings") or extract_numerical_settings(spec, result))
    return out, dict(
        engine=engine,
        solver_adapter=result["solver_adapter"],
        backend_id=backend,
        fidelity_tier=tier,
        elapsed_s=elapsed,
        provenance=result["provenance"],
        validation_status=result["validation_status"],
        physics_status=verified["physics_status"],
        estimated_cost_units=tier_cost(tier) * spec["max_trials"],
        actual_cost=cost,
        numerical_settings=numerical,
    )


def reference_measurements(record, source):
    if source == LICENSED:
        if any(obj.get(flag, False) is not False for obj in (record, record["result"])
               for flag in ("mock_session", "synthetic", "demo_only", "stub", "mock", "surrogate")):
            raise ValueError("A mock session cannot be a licensed reference")
        result = record["result"]
        expected = record["spec"]["engine"] + "_lumerical"
        if result.get("solver_adapter") != expected:
            raise ValueError("Licensed reference requires the engine's native solver_adapter")
        declarations = [obj.get(field) for obj in (record, result, record["spec"])
                        for field in ("summary", "assumptions", "model_assumptions", "provenance", "reference_source")]
        if re.search(r"analytic|demo|surrogate|stub|mock|synthetic|simulated data|offline|l1_|scipy|open-numerical",
                     json.dumps(declarations, ensure_ascii=False), re.I):
            raise ValueError("Synthetic declaration contradicts licensed reference")
        return measurements(record, L2)
    if source != OFFLINE:
        raise ValueError("Unknown reference source")
    if record.get("mock_session") is True:
        # Check the adapter wire contract first, then explicitly label the simulated evidence.
        values, info = measurements(record, L2)
        info.update(mock_session=True, provenance="analytic-demo", validation_status="demo_only")
        return values, info
    return measurements(record, "L0_analytic")


def _error_row(cid, kid, name, observed, expected):
    abs_err = abs(observed - expected)
    unit = _metric_unit(name)
    is_db = _is_db_metric(name)
    if is_db:
        rel_err = None
        rel_err_pct = None
        omitted_reason = "db_metric_uses_abs_delta"
        primary_kind = "abs_db"
    elif abs(expected) < NEAR_ZERO_REFERENCE_THRESHOLD:
        rel_err = None
        rel_err_pct = None
        omitted_reason = "near_zero_reference"
        primary_kind = "abs"
    else:
        rel_err = abs_err / abs(expected)
        rel_err_pct = rel_err * 100.0
        omitted_reason = None
        primary_kind = "abs"
    return dict(
        candidate_id=cid,
        corner_id=kid,
        metric=name,
        unit=unit,
        primary_error_kind=primary_kind,
        proxy=observed,
        reference=expected,
        abs_err=abs_err,
        absolute_error=abs_err,
        relative_error=rel_err,
        rel_err_pct=rel_err_pct,
        rel_err_omitted_reason=omitted_reason,
    )


def compare(candidate, reference, source):
    cal_meta = calibration_metadata(source)
    ref_contract = build_pairing_contract(reference["spec"], reference.get("result"))
    cand_contract = build_pairing_contract(candidate["spec"], candidate.get("result"))
    if "pairing_contract" in reference and reference["pairing_contract"] is not None:
        validate_pairing_contract(reference["pairing_contract"], ref_contract)
    if "pairing_contract" in candidate and candidate["pairing_contract"] is not None:
        validate_pairing_contract(candidate["pairing_contract"], cand_contract)
    validate_pairing_contract(cand_contract, ref_contract)

    digest = fingerprint(reference["spec"])
    if fingerprint(candidate["spec"]) != digest:
        raise ValueError("Mismatched physical specs")
    ref, right = reference_measurements(reference, source)
    proxy, left = measurements(candidate, L1)
    rows = []
    for cid, kid in sorted(ref):
        for name, expected in sorted(ref[cid, kid].items()):
            observed = proxy[cid, kid][name]
            rows.append(_error_row(cid, kid, name, observed, expected))
    return dict(
        reference_source=source,
        **cal_meta,
        device_pack=ref_contract["device_pack"],
        stack_id=ref_contract["stack_id"],
        spec_sha256=digest,
        pairing_contract=ref_contract,
        proxy=left,
        reference=right,
        errors=rows,
    )


def _percentile(sorted_vals, q):
    if not sorted_vals:
        raise ValueError("Empty sample for percentile")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(floor(pos))
    hi = int(ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def summarize_pairs(pairs, rejected_cases=None):
    """Aggregate paired absolute errors and rejection rates by (device_pack, stack_id, metric)."""
    rejected = rejected_cases or {}
    group_paired_counts = {}
    group_rejected_counts = {}
    metric_samples = {}
    metric_units = {}

    for _name, pair in sorted(pairs.items()):
        pack = pair.get("device_pack") or (pair.get("pairing_contract") or {}).get("device_pack") or "unknown"
        stack = pair.get("stack_id") or (pair.get("pairing_contract") or {}).get("stack_id") or "soi_220nm"
        gkey = (pack, stack)
        group_paired_counts[gkey] = group_paired_counts.get(gkey, 0) + 1
        for err in pair.get("errors") or ():
            mkey = (pack, stack, err["metric"])
            val = err["abs_err"] if "abs_err" in err else err["absolute_error"]
            metric_samples.setdefault(mkey, []).append(float(val))
            metric_units[mkey] = err.get("unit") or _metric_unit(err["metric"])

    for _name, info in sorted(rejected.items()):
        pack = info.get("device_pack") or "unknown"
        stack = info.get("stack_id") or "soi_220nm"
        gkey = (pack, stack)
        group_rejected_counts[gkey] = group_rejected_counts.get(gkey, 0) + 1

    all_groups = sorted(set(group_paired_counts) | set(group_rejected_counts))
    by_pack_stack = []
    rate_by_group = {}
    for pack, stack in all_groups:
        n_paired = group_paired_counts.get((pack, stack), 0)
        n_rej = group_rejected_counts.get((pack, stack), 0)
        total = n_paired + n_rej
        rate = (n_rej / total) if total else 0.0
        rate_by_group[(pack, stack)] = (n_paired, n_rej, total, rate)
        by_pack_stack.append(dict(
            device_pack=pack,
            stack_id=stack,
            paired_cases=n_paired,
            rejected_cases=n_rej,
            total_cases=total,
            rejection_rate=rate,
        ))

    by_pack_stack_metric = []
    seen_groups_with_metrics = set()
    for pack, stack, metric in sorted(metric_samples):
        vals = sorted(metric_samples[(pack, stack, metric)])
        n_paired, n_rej, total, rate = rate_by_group[(pack, stack)]
        seen_groups_with_metrics.add((pack, stack))
        by_pack_stack_metric.append(dict(
            device_pack=pack,
            stack_id=stack,
            metric=metric,
            unit=metric_units[(pack, stack, metric)],
            count=len(vals),
            median_abs_err=_percentile(vals, 50.0),
            p95_abs_err=_percentile(vals, 95.0),
            max_abs_err=float(vals[-1]),
            paired_cases=n_paired,
            rejected_cases=n_rej,
            total_cases=total,
            rejection_rate=rate,
        ))

    for pack, stack in all_groups:
        if (pack, stack) not in seen_groups_with_metrics:
            n_paired, n_rej, total, rate = rate_by_group[(pack, stack)]
            by_pack_stack_metric.append(dict(
                device_pack=pack,
                stack_id=stack,
                metric=None,
                unit=None,
                count=0,
                median_abs_err=None,
                p95_abs_err=None,
                max_abs_err=None,
                paired_cases=n_paired,
                rejected_cases=n_rej,
                total_cases=total,
                rejection_rate=rate,
            ))

    total_paired = len(pairs)
    total_rejected = len(rejected)
    total_all = total_paired + total_rejected
    return dict(
        by_pack_stack_metric=by_pack_stack_metric,
        by_pack_stack=by_pack_stack,
        overall=dict(
            paired_cases=total_paired,
            rejected_cases=total_rejected,
            total_cases=total_all,
            rejection_rate=(total_rejected / total_all) if total_all else 0.0,
        ),
    )


def offline_run(spec, *, work_dir=None, upstream_files=None):
    """Only local L0/L1 adapters. Never dispatch a loaded L2 spec."""
    if spec["execution_mode"] != "demo" or checked_spec(spec)[1] not in ("L0_analytic", L1):
        raise ValueError("Offline runner requires a demo spec")
    options = {"work_dir": work_dir}
    if upstream_files:
        options["upstream_files"] = upstream_files
    start = perf_counter()
    result = select(spec).run(normalize_spec_for_execution(spec), **options)
    elapsed = perf_counter() - start
    attached = attach_evidence_v2(spec, result)
    return dict(
        spec=spec,
        result=attached,
        elapsed_s=elapsed,
        pairing_contract=build_pairing_contract(spec, attached),
        numerical_settings=extract_numerical_settings(spec, attached),
    )


def _verify_offline_artifact_noncommercial(local_path, role):
    if role == "temperature_map":
        meta = read_thermal_mat(local_path).get("metadata") or {}
    elif role == "sparam_compact_model":
        meta = parse_sparam(local_path.read_text(encoding="utf-8")).get("metadata") or {}
    else:
        return
    if meta.get("provenance") == "lumerical" or meta.get("fidelity_tier") == L2:
        raise ValueError("Pure open-source chain cannot consume commercial Lumerical upstream artifacts")


def paired_report(path, *, backends=None, allow_case_rejections=False, require_open_source=False):
    """Read data only. The only paths derived from records are pinned, local artifact digests."""
    path = Path(path).resolve()
    with path.open("rb") as stream:
        raw = stream.read(MAX_FILE + 1)
    if len(raw) > MAX_FILE:
        raise ValueError("Reference archive exceeds 32 MiB")
    archive = json.loads(raw.decode("utf-8-sig"), parse_constant=no_constant)
    source = archive["reference_source"]
    if archive["format"] != "photonbench-reference-v1" or source not in (OFFLINE, LICENSED):
        raise ValueError("Invalid reference format")
    if require_open_source and source != OFFLINE:
        raise ValueError("Pure open-source chain cannot consume licensed Lumerical references")
    if source == LICENSED and not all(isinstance(archive.get(k), str) and archive[k].strip()
                                     for k in ("workstation_run_id", "solver_version")):
        raise ValueError("Licensed references require workstation run ID and solver version")
    expected = ("lumerical", "needs_review") if source == LICENSED else ("analytic-demo", "demo_only")
    if (archive.get("provenance"), archive.get("validation_status")) != expected:
        raise ValueError("Inconsistent archive provenance")
    cases = archive["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Empty reference archive")

    cal_meta = calibration_metadata(source)
    pairs = {}
    rejected_cases = {}
    for name, ref in sorted(cases.items()):
        try:
            reference_measurements(ref, source)
            spec = deepcopy(ref["spec"])
            spec.update(execution_mode="demo", fidelity_tier=L1, max_cost_units=tier_cost(L1) * spec["max_trials"])
            spec.pop("solver_backend", None)
            if backends and spec["engine"] in backends:
                spec["solver_backend"] = backends[spec["engine"]]
            spec["solver_backend"] = checked_spec(spec)[2]
            files = {}
            for artifact in spec.get("upstream_artifacts", []):
                role = artifact["role"]
                suffix = {"temperature_map": ".mat", "sparam_compact_model": ".sparam"}[role]
                digest = artifact.get("sha256")
                if not digest:
                    raise ValueError("Unpinned reference input")
                local = (path.parent / (digest + suffix)).resolve()
                if local.parent != path.parent or sha256(local.read_bytes()).hexdigest() != digest:
                    raise ValueError("Reference artifact mismatch")
                if source == OFFLINE:
                    _verify_offline_artifact_noncommercial(local, role)
                files[artifact["asset_id"]] = local
            proxy = offline_run(spec, upstream_files=files)
            pairs[name] = compare(proxy, ref, source)
        except ValueError as exc:
            if not allow_case_rejections:
                raise
            ref_spec = ref.get("spec") if isinstance(ref, dict) else {}
            src_obj = (ref_spec or {}).get("project_source") or {}
            rejected_cases[name] = dict(
                device_pack=(ref_spec or {}).get("device_pack") or "unknown",
                stack_id=src_obj.get("stack_id") or "soi_220nm",
                reason=str(exc),
            )
    return dict(
        format="photonbench-pairs-v1",
        reference_source=source,
        **cal_meta,
        validation_status="needs_review",
        workstation_run_id=archive.get("workstation_run_id"),
        solver_version=archive.get("solver_version"),
        reference_sha256=sha256(raw).hexdigest(),
        pairs=pairs,
        rejected_cases=rejected_cases,
        summary=summarize_pairs(pairs, rejected_cases),
    )


def open_source_paired_report(path, *, backends=None, allow_case_rejections=False):
    """Pure open-source verification entry point forbidding licensed references or commercial upstream artifacts."""
    return paired_report(
        path,
        backends=backends,
        allow_case_rejections=allow_case_rejections,
        require_open_source=True,
    )

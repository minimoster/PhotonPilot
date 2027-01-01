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
from photonpilot_worker.device_packs.builders_passive import mmi_reference_planes, strip_fde_builder_walls_um
from photonpilot_worker.engines.interconnect_solver import (
    load_validated_sparam,
    validate_circuit_sparam,
    validate_interconnect_modes,
)
from photonpilot_worker.engines.passive_common import _compute_spectral_metrics, resolve_trial_tuples, wavelength_grid
from photonpilot_worker.engines.sparam import parse_sparam
from photonpilot_worker.engines.thermal_map import read_thermal_mat
from photonpilot_worker.guardrails import THERMAL, backend_key, normalize_spec_for_execution, preflight_guardrails, resolve_stack
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, is_finite, tier_cost, verify_execution_evidence
from photonpilot_worker.solvers import select

OFFLINE = "offline_reference"
LICENSED = "licensed_lumerical_l2"
L1 = "L1_fast_physics"
L2 = "L2_high_fidelity_lumerical"
CALIBRATION_MODE_LICENSED = "licensed_l2_calibration"
CALIBRATION_MODE_OPEN = "open_source_offline_check"
NEAR_ZERO_REFERENCE_THRESHOLD = 1e-3

# Discretization-only numerical knobs (physical boundary conditions such as boundary_condition are NEVER included).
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
})
_ALLOWED_NUMERICAL_KEYS = _NUMERICAL_SETTING_KEYS | frozenset({
    "eim_dx_um",
    "eim_extent_um",
    "thermal_step_um",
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
    "builder_id",
    "stack_id",
    "excitation_port",
    "signal_ports",
    "mode_order",
    "polarization",
    "boundary_condition",
    "reference_planes",
    "wavelength_grid_nm",
    "metric_formula",
)
_COMMERCIAL_BACKENDS = frozenset({"l2_lumerical_native"})


def _strict_equal(a, b):
    """Recursive equality that distinguishes bool from int/float."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return isfinite(a) and isfinite(b) and float(a) == float(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _is_commercial_backend(value):
    if not isinstance(value, str):
        return False
    low = value.strip().lower()
    return low in _COMMERCIAL_BACKENDS or low.startswith("l2_") or "lumerical" in low


def _check_no_commercial_markers(mapping, label):
    if not isinstance(mapping, dict):
        return
    if "commercial_dependency" in mapping:
        val = mapping["commercial_dependency"]
        if type(val) is not bool or val is not False:
            raise ValueError(f"{label} declares commercial_dependency={val!r}")
    if "calibration_mode" in mapping and mapping["calibration_mode"] not in (None, CALIBRATION_MODE_OPEN):
        raise ValueError(f"{label} declares non-open calibration_mode={mapping['calibration_mode']!r}")
    if "reference_source" in mapping and mapping["reference_source"] not in (None, OFFLINE):
        raise ValueError(f"{label} declares non-open reference_source={mapping['reference_source']!r}")
    for key in ("backend_id", "solver_backend"):
        if key in mapping and _is_commercial_backend(mapping[key]):
            raise ValueError(f"{label} references commercial backend '{mapping[key]}'")
    if mapping.get("fidelity_tier") == L2:
        raise ValueError(f"{label} declares commercial tier '{L2}'")
    if mapping.get("execution_mode") == "lumerical":
        raise ValueError(f"{label} declares commercial execution_mode 'lumerical'")
    prov = mapping.get("provenance")
    if isinstance(prov, str) and "lumerical" in prov.lower():
        raise ValueError(f"{label} declares commercial provenance '{prov}'")
    adapter = mapping.get("solver_adapter")
    if isinstance(adapter, str) and "lumerical" in adapter.lower():
        raise ValueError(f"{label} declares commercial solver_adapter '{adapter}'")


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


def _boundary_condition_for_spec(spec):
    engine = spec["engine"]
    if spec.get("solver_backend") == "l1_femwell":
        return "Metal"
    if engine == "heat":
        return "bottom_isothermal_sink_300K_adiabatic_sides"
    if engine == "interconnect":
        return "port_terminated_circuit"
    bc = (spec.get("solver_settings") or {}).get("boundary_condition", "PML")
    if not isinstance(bc, str) or not bc.strip():
        raise ValueError("Invalid boundary_condition")
    return bc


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
    if backend == "l1_femwell":
        out.setdefault("mesh_nm", 20)
        out.setdefault("boundary_um", 2)
        out.setdefault("num_modes", 2)
    elif backend == "l1_scipy_fdms":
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


def _validate_numerical_settings(record, expected_numerical):
    """Verify outer numerical_settings (when present) contains only allowed keys and matches verified evidence."""
    if "numerical_settings" not in record or record["numerical_settings"] is None:
        return expected_numerical
    declared = record["numerical_settings"]
    if not isinstance(declared, dict):
        raise ValueError("numerical_settings must be a dict")
    disallowed = sorted(set(declared) - _ALLOWED_NUMERICAL_KEYS)
    if disallowed:
        raise ValueError(f"Non-numerical field(s) in numerical_settings: {', '.join(disallowed)}")
    for key, val in declared.items():
        if isinstance(val, bool):
            raise ValueError(f"Invalid boolean value in numerical_settings['{key}']")
    if not _strict_equal(declared, expected_numerical):
        raise ValueError("numerical_settings inconsistent with verified execution evidence")
    return expected_numerical


def physical_inputs(spec):
    """Extract only physical device/excitation/grid/BC inputs, excluding dispatch and numerical discretization."""
    physical = {
        k: deepcopy(v)
        for k, v in spec.items()
        if k not in {"execution_mode", "solver_backend", "fidelity_tier", "max_cost_units"}
    }
    kept = {}
    if "solver_settings" in physical and isinstance(physical["solver_settings"], dict):
        kept = {k: v for k, v in physical["solver_settings"].items() if k not in _NUMERICAL_SETTING_KEYS}
    # Normalize optical physical boundary_condition so default PML equals explicit PML, while Metal != PML.
    if spec.get("engine") in ("fdtd", "mode_varfdtd", "mode_fde", "mode_eme"):
        kept["boundary_condition"] = _boundary_condition_for_spec(spec)
    if kept:
        physical["solver_settings"] = kept
    else:
        physical.pop("solver_settings", None)
    return physical


def fingerprint(spec):
    """Freeze physical inputs (including physical BCs; excluding dispatch, tier budget, and numerical mesh settings)."""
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


def _mode_contract(spec, result=None):
    if spec["engine"] == "heat":
        return None, None
    mappings = spec.get("port_mappings") or []
    spec_modes = {m["port_id"]: int(m["mode_index"]) for m in mappings} if mappings else None
    samples = (result or {}).get("s_matrix") or []
    observed_modes = [s["mode_indices"] for s in samples if "mode_indices" in s]
    if observed_modes:
        first = observed_modes[0]
        if any(m != first for m in observed_modes[1:]):
            raise ValueError("Inconsistent mode_indices across S-matrix samples")
        if spec_modes is not None and first != spec_modes:
            raise ValueError("Observed S-matrix mode_indices conflict with spec port_mappings")
        spec_modes = {k: int(v) for k, v in first.items()}
    if spec_modes:
        unique = set(spec_modes.values())
        if len(unique) == 1:
            order = next(iter(unique))
            return order, ("TE0" if order == 1 else f"mode_{order}")
        return spec_modes, "multi_mode"
    return 1, "TE0"


def _resolve_upstream_sparam_path(spec, upstream_files):
    if not upstream_files:
        return None
    for art in spec.get("upstream_artifacts") or ():
        if art.get("role") == "sparam_compact_model":
            aid = art.get("asset_id")
            if aid in upstream_files:
                return Path(upstream_files[aid])
            if "sparam_compact_model" in upstream_files:
                return Path(upstream_files["sparam_compact_model"])
    return None


def build_pairing_contract(spec, result=None, *, upstream_files=None):
    """Build the locked pairing contract from spec, observed result evidence, and upstream artifacts."""
    engine = spec["engine"]
    pack_id = spec["device_pack"]
    src = spec["project_source"]
    builder = src.get("builder_id")
    stack_id = src.get("stack_id") or "soi_220nm"
    grid = [] if engine == "heat" else [round(float(w), 9) for w in wavelength_grid(spec)]
    mode_order, polarization = _mode_contract(spec, result)
    boundary_condition = _boundary_condition_for_spec(spec)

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
            boundary_condition=boundary_condition,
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
            boundary_condition=boundary_condition,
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
        ref_planes = mmi_reference_planes(spec, engine=engine)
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
            boundary_condition=boundary_condition,
            reference_planes=ref_planes,
            wavelength_grid_nm=grid,
            metric_formula=formulas,
        )

    if engine == "interconnect" and builder == "thermo_optic_mzi_switch":
        validate_interconnect_modes(spec)
        if mode_order != 1 or polarization != "TE0":
            raise ValueError(
                f"INTERCONNECT calibration only supports fundamental TE0 (mode 1); got mode_order={mode_order!r}, polarization={polarization!r}"
            )
        excitations = {g.get("port_in", "p1") for g in spec["goals_v2"]}
        if len(excitations) != 1:
            raise ValueError("Conflicting circuit excitation ports across goals")
        p_in = next(iter(excitations))
        explicit_outs = {g.get("port_out") for g in spec["goals_v2"] if g.get("port_out")}
        if len(explicit_outs) > 1:
            raise ValueError("Conflicting circuit output ports across goals")
        obs_ports = _observed_s_ports(result) if result is not None else None
        has_sparam = any(a.get("role") == "sparam_compact_model" for a in (spec.get("upstream_artifacts") or ()))
        sp_path = _resolve_upstream_sparam_path(spec, upstream_files)
        upstream_planes = None
        if sp_path is not None:
            sp_model = load_validated_sparam(sp_path, grid)
            validate_circuit_sparam(spec, sp_model)
            upstream_planes = {p: round(float(v), 9) for p, v in sp_model["reference_planes_um"].items()}
            sp_modes = sp_model.get("mode_indices") or {}
            if sp_modes:
                unique_m = set(sp_modes.values())
                mode_order = next(iter(unique_m)) if len(unique_m) == 1 else dict(sp_modes)
            sp_labels = set((sp_model.get("mode_labels") or {}).values())
            if len(sp_labels) == 1:
                lbl = next(iter(sp_labels))
                polarization = "TE0" if lbl in ("TE0", "TE") else lbl
            elif len(sp_labels) > 1:
                polarization = "multi_mode"
            if mode_order != 1 or polarization != "TE0":
                raise ValueError(
                    f"INTERCONNECT calibration only supports fundamental TE0 (mode 1); upstream .sparam declares mode_order={mode_order!r}, polarization={polarization!r}"
                )
        elif has_sparam:
            upstream_planes = {"p1": 0.0, "p2": 0.0, "p3": 0.0}

        native = spec.get("execution_mode") == "lumerical"
        splitter = has_sparam and len(upstream_planes) == 3
        if native:
            mapped = ports_for_pack(pack_id, builder, spec.get("port_mappings"))
            if len(mapped) < 2 or mapped[0] != p_in or mapped[1] == p_in:
                raise ValueError("Invalid ONA channel mapping")
            default_port = mapped[1]
            allowed = {default_port}
            valid_outputs = (allowed,)
        else:
            default_port = "p2" if splitter else "p3"
            allowed = {"p2"} if splitter else {"p3", "p4"}
            required = {"p2"} if splitter else {"p2", "p3", "p4"}
            valid_outputs = (required, required | {"p1"})
        # _observed_s_ports checks that every wavelength and trial has the same outputs.
        if obs_ports is not None and set(obs_ports) not in valid_outputs:
            raise ValueError("Pairing contract mismatch on MZI signal_ports")
        targets = {g.get("port_out") or default_port for g in spec["goals_v2"]}
        if len(targets) != 1 or not targets <= allowed:
            raise ValueError("Invalid or conflicting MZI output ports")
        signal_ports = list(targets)
        topology = "1x2_splitter_y_branch_mzi" if native or splitter else "2x2_mzi_switch"
        formulas = {}
        for goal in spec["goals_v2"]:
            metric = goal["metric"]
            if metric not in ("insertion_loss_db", "IL_max_db") or goal.get("port_in", "p1") != "p1":
                raise ValueError("No raw evidence verifier for goal")
            band = goal.get("band_nm")
            scope = f" over [{band[0]}, {band[1]}] nm" if band else " over full wavelength grid"
            formulas[metric] = f"max_wl(-10*log10(max(1e-12, |S({signal_ports[0]}, {p_in}, wl)|^2))){scope}"
        formulas["passivity_gate"] = "max_wl(sum(|S(p, p_in, wl)|^2)) <= 1.002"
        ref_planes = {
            "definition": "circuit_port_reference",
            "topology": topology,
            "input_port": p_in,
            "output_ports": list(signal_ports),
        }
        if upstream_planes is not None:
            ref_planes["upstream_sparam_reference_planes_um"] = upstream_planes
        return dict(
            device_pack=pack_id,
            builder_id=builder,
            stack_id=stack_id,
            excitation_port=p_in,
            signal_ports=signal_ports,
            mode_order=mode_order,
            polarization=polarization,
            boundary_condition=boundary_condition,
            reference_planes=ref_planes,
            wavelength_grid_nm=grid,
            metric_formula=formulas,
        )

    raise ValueError("No raw evidence verifier for this calibration case")


def _validate_contract_schema(contract):
    """Strictly validate contract field types, explicitly rejecting bool masquerading as int."""
    if not isinstance(contract, dict):
        raise ValueError("Pairing contract mismatch: contract must be a structured dict")
    for field in _CONTRACT_COMPARE_FIELDS:
        if field not in contract:
            raise ValueError(f"Pairing contract missing required field '{field}'")
    for str_field in ("device_pack", "stack_id", "boundary_condition"):
        val = contract[str_field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Pairing contract type error: {str_field} must be a non-empty string")
    for opt_str in ("builder_id", "excitation_port", "polarization"):
        val = contract[opt_str]
        if val is not None and (not isinstance(val, str) or not val.strip()):
            raise ValueError(f"Pairing contract type error: {opt_str} must be a string or null")
    sig_ports = contract["signal_ports"]
    if not isinstance(sig_ports, list) or any(not isinstance(p, str) or not p.strip() for p in sig_ports):
        raise ValueError("Pairing contract type error: signal_ports must be a list of non-empty strings")
    mo = contract["mode_order"]
    if mo is not None:
        if isinstance(mo, bool):
            raise ValueError("Pairing contract type error: mode_order cannot be bool")
        if isinstance(mo, dict):
            if not mo or any(not isinstance(k, str) or type(v) is not int or v < 1 for k, v in mo.items()):
                raise ValueError("Pairing contract type error: mode_order map must have positive integer values")
        elif type(mo) is not int or mo < 1:
            raise ValueError("Pairing contract type error: mode_order must be a positive integer, map, or null")
    if not isinstance(contract["reference_planes"], dict):
        raise ValueError("Pairing contract type error: reference_planes must be a dict")
    grid = contract["wavelength_grid_nm"]
    if not isinstance(grid, list) or any(type(w) not in (int, float) or not isfinite(w) or w <= 0 for w in grid):
        raise ValueError("Pairing contract type error: wavelength_grid_nm must be a list of positive finite numbers")
    mf = contract["metric_formula"]
    if not isinstance(mf, dict) or not mf or any(not isinstance(k, str) or not isinstance(v, str) for k, v in mf.items()):
        raise ValueError("Pairing contract type error: metric_formula must be a non-empty string map")


def validate_pairing_contract(candidate_contract, reference_contract):
    """Fail closed when any locked pairing contract field has invalid type or differs."""
    _validate_contract_schema(candidate_contract)
    _validate_contract_schema(reference_contract)
    mismatches = [
        field for field in _CONTRACT_COMPARE_FIELDS
        if not _strict_equal(candidate_contract[field], reference_contract[field])
    ]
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
        if spec.get("solver_backend") == "l1_femwell" and any(g["metric"] == "te_fraction" for g in spec["goals_v2"]):
            raw["te_fraction"] = modes[0]["overlap"]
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
        # Check the entire trial before band selection. A single dark channel is valid.
        channels = contract["signal_ports"] if spec["execution_mode"] == "lumerical" else (
            ("p2",) if contract["reference_planes"]["topology"] == "1x2_splitter_y_branch_mzi" else ("p3", "p4")
        )
        if not any(any(s["outputs"][port]) for s in samples for port in channels):
            raise ValueError("Zero MZI transmission across the entire spectrum")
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
            port, = contract["signal_ports"]
            if (goal.get("port_out") or port) != port or any(port not in s["outputs"] for s in scoped):
                raise ValueError("Missing circuit transmission evidence")
            powers = [sum(x * x for x in s["outputs"][port]) for s in scoped]
            raw[goal["metric"]] = -10 * log10(max(1e-12, min(powers)))
    else:
        raise ValueError("No raw evidence verifier for this calibration case")
    if any(goal["metric"] not in raw for goal in spec["goals_v2"]):
        raise ValueError("No raw evidence verifier for goal")
    for name, expected in raw.items():
        if name not in metrics or abs(metrics[name] - expected) > tolerance:
            raise ValueError(f"{name} inconsistent with raw evidence")
    return {**raw, **derived}


def measurements(record, tier, *, upstream_files=None, require_open_source=False):
    if not isinstance(record, dict):
        raise ValueError("Case record must be a dict")
    spec = record.get("spec")
    result = record.get("result")
    if not isinstance(spec, dict):
        raise ValueError("Case record missing valid spec object")
    if not isinstance(result, dict):
        raise ValueError("Case record missing valid result object")
    if require_open_source:
        _check_no_commercial_markers(record, "Open-source record")
        _check_no_commercial_markers(spec, "Open-source spec")
        _check_no_commercial_markers(result, "Open-source result")
    engine, actual, backend = checked_spec(spec)
    if actual != tier or result.get("backend_id") != backend or result.get("fidelity_tier") != actual:
        raise ValueError("Reference tier or backend does not match the recorded solve")
    verified = verify_execution_evidence(spec, result, source_sha256=record.get("source_sha256", ""))
    if verified["physics_status"] == "physically_invalid" or result.get("physics_status") == "physically_invalid":
        raise ValueError("physically_invalid records cannot supply calibration evidence")
    if not isinstance(result.get("solver_adapter"), str) or not result["solver_adapter"].strip():
        raise ValueError("Missing solver_adapter")
    if "elapsed_s" not in record:
        raise ValueError("Case record missing elapsed_s")
    elapsed, cost = record["elapsed_s"], record.get("actual_cost")
    if cost is not None and (not isinstance(cost, dict) or "amount" not in cost or "unit" not in cost):
        raise ValueError("Invalid actual_cost")
    for value in [elapsed] + ([] if cost is None else [cost["amount"]]):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("Invalid time or cost")
    if cost is not None and (not isinstance(cost["unit"], str) or not cost["unit"].strip()):
        raise ValueError("Actual cost requires a unit")
    contract = build_pairing_contract(spec, result, upstream_files=upstream_files)
    if "pairing_contract" in record and record["pairing_contract"] is not None:
        validate_pairing_contract(record["pairing_contract"], contract)
    trial_planes = (contract.get("reference_planes") or {}).get("trial_planes_um")
    if isinstance(trial_planes, dict):
        plane_keys = {
            (cid, kid)
            for cid, corners_map in trial_planes.items()
            if isinstance(corners_map, dict)
            for kid in corners_map
        }
        result_keys = {(row["candidate_id"], row["corner_id"]) for row in result["candidate_results"]}
        if plane_keys != result_keys:
            raise ValueError("Reference plane trial set does not match candidate_results trial set")
    expected_numerical = extract_numerical_settings(spec, result)
    numerical = _validate_numerical_settings(record, expected_numerical)
    out = {}
    for row in result["candidate_results"]:
        key = row["candidate_id"], row["corner_id"]
        out[key] = _verified_values(spec, result, row, contract=contract)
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


def reference_measurements(record, source, *, upstream_files=None, require_open_source=False):
    if not isinstance(record, dict) or not isinstance(record.get("spec"), dict) or not isinstance(record.get("result"), dict):
        raise ValueError("Reference record missing valid spec or result object")
    if source == LICENSED:
        if require_open_source:
            raise ValueError("Pure open-source chain cannot consume licensed Lumerical references")
        if any(obj.get(flag, False) is not False for obj in (record, record["result"])
               for flag in ("mock_session", "synthetic", "demo_only", "stub", "mock", "surrogate")):
            raise ValueError("A mock session cannot be a licensed reference")
        if record.get("commercial_dependency") is False or record.get("calibration_mode") == CALIBRATION_MODE_OPEN:
            raise ValueError("Contradictory open-source marker on licensed reference record")
        result = record["result"]
        expected = record["spec"]["engine"] + "_lumerical"
        if result.get("solver_adapter") != expected:
            raise ValueError("Licensed reference requires the engine's native solver_adapter")
        declarations = [obj.get(field) for obj in (record, result, record["spec"])
                        for field in ("summary", "assumptions", "model_assumptions", "provenance", "reference_source")]
        if re.search(r"analytic|demo|surrogate|stub|mock|synthetic|simulated data|offline|l1_|scipy|open-numerical",
                     json.dumps(declarations, ensure_ascii=False), re.I):
            raise ValueError("Synthetic declaration contradicts licensed reference")
        return measurements(record, L2, upstream_files=upstream_files)
    if source != OFFLINE:
        raise ValueError("Unknown reference source")
    if require_open_source:
        _check_no_commercial_markers(record, "Open-source reference record")
        _check_no_commercial_markers(record.get("spec"), "Open-source reference spec")
        _check_no_commercial_markers(record.get("result"), "Open-source reference result")
        return measurements(record, "L0_analytic", upstream_files=upstream_files)
    # Even in non-strict offline mode, reject explicit commercial_dependency or licensed record labels.
    if record.get("commercial_dependency") is True or record.get("reference_source") == LICENSED or record.get("calibration_mode") == CALIBRATION_MODE_LICENSED:
        raise ValueError("Offline reference record contradicts non-commercial provenance")
    if record.get("mock_session") is True:
        # Check the adapter wire contract first, then explicitly label the simulated evidence.
        values, info = measurements(record, L2, upstream_files=upstream_files)
        info.update(mock_session=True, provenance="analytic-demo", validation_status="demo_only")
        return values, info
    _check_no_commercial_markers(record, "Offline reference record")
    _check_no_commercial_markers(record.get("spec"), "Offline reference spec")
    _check_no_commercial_markers(record.get("result"), "Offline reference result")
    return measurements(record, "L0_analytic", upstream_files=upstream_files)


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


def _verify_declared_upstream_noncommercial(spec, upstream_files, *, require_files=False):
    declared = spec.get("upstream_artifacts")
    if not declared:
        return
    if not isinstance(declared, list):
        raise ValueError("Invalid upstream_artifacts declaration")
    for artifact in declared:
        if not isinstance(artifact, dict):
            raise ValueError("Malformed upstream artifact entry")
        role = artifact.get("role")
        asset_id = artifact.get("asset_id")
        if role not in ("temperature_map", "sparam_compact_model"):
            raise ValueError(f"Unsupported or missing upstream artifact role: {role!r}")
        if not isinstance(asset_id, str) or not asset_id.strip():
            raise ValueError("Upstream artifact declaration missing required 'asset_id'")
        local = None
        if upstream_files:
            if asset_id in upstream_files:
                local = Path(upstream_files[asset_id])
            elif role in upstream_files:
                local = Path(upstream_files[role])
        if local is None:
            if require_files:
                raise ValueError(
                    f"Pure open-source compare requires upstream_files for '{asset_id}' ({role}) to verify non-commercial provenance"
                )
            continue
        digest = artifact.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest.lower()):
            raise ValueError("Unpinned reference input")
        if sha256(local.read_bytes()).hexdigest() != digest.lower():
            raise ValueError("Reference artifact mismatch")
        _verify_offline_artifact_noncommercial(local, role)


_FDE_WALLS = ("fde_x_min_um", "fde_x_max_um", "fde_z_min_um", "fde_z_max_um")


def _same_fde_walls(first, second):
    if any(abs(first[k] - second[k]) > 1e-9 for k in _FDE_WALLS):
        raise ValueError("Mismatched FDE metal wall positions relative to the core")


def _verified_fde_walls(record):
    spec, result = record["spec"], record["result"]
    backend = result.get("backend_id") or spec.get("solver_backend")
    if (spec.get("engine") != "mode_fde" or spec.get("device_pack") != "strip_waveguide"
            or spec.get("project_source", {}).get("builder_id") != "strip"
            or (spec.get("project_source", {}).get("stack_id") or "soi_220nm") != "soi_220nm"
            or len(result.get("candidate_results") or ()) != 1):
        raise ValueError("Missing comparable FDE metal wall evidence")
    if backend == "l1_femwell":
        [(cid, kid, values)], _ = resolve_trial_tuples(spec)
        row = result["candidate_results"][0]
        if (row.get("candidate_id"), row.get("corner_id")) != (cid, kid):
            raise ValueError("Unbound Femwell FDE wall evidence")
        width, height = values.get("width", 500) / 1000, values.get("height", 220) / 1000
        margin = (spec.get("solver_settings") or {}).get("boundary_um", 2)
        approved = dict(zip(_FDE_WALLS, (-width / 2 - margin, width / 2 + margin,
                                          -height / 2 - margin, height / 2 + margin)))
    elif backend == "l2_lumerical_native" and spec["project_source"].get("mode") == "parameterized_builder":
        if result.get("solver_adapter") != "mode_fde_lumerical":
            raise ValueError("Missing native FDE metal wall evidence")
        approved = strip_fde_builder_walls_um(resolve_stack(spec)["core_thickness_nm"])
        row = result["candidate_results"][0]
    else:
        raise ValueError("Missing comparable FDE metal wall evidence")
    metrics = row.get("metrics_map") or {}
    if any(type(metrics.get(k)) not in (int, float) or not isfinite(metrics[k]) for k in _FDE_WALLS):
        raise ValueError("Missing FDE metal wall readback")
    actual = {k: metrics[k] for k in _FDE_WALLS}
    try:
        _same_fde_walls(actual, approved)
    except ValueError as exc:
        raise ValueError("FDE metal wall evidence contradicts approved geometry") from exc
    return actual


def compare(candidate, reference, source, *, upstream_files=None, require_open_source=False):
    cal_meta = calibration_metadata(source)
    if not isinstance(candidate, dict) or not isinstance(candidate.get("spec"), dict):
        raise ValueError("Candidate record missing valid spec object")
    if not isinstance(reference, dict) or not isinstance(reference.get("spec"), dict):
        raise ValueError("Reference record missing valid spec object")
    if require_open_source:
        if source != OFFLINE:
            raise ValueError("Pure open-source chain cannot consume licensed Lumerical references")
        _check_no_commercial_markers(candidate, "Open-source candidate record")
        _check_no_commercial_markers(candidate.get("spec"), "Open-source candidate spec")
        _check_no_commercial_markers(candidate.get("result"), "Open-source candidate result")
        _check_no_commercial_markers(reference, "Open-source reference record")
        _check_no_commercial_markers(reference.get("spec"), "Open-source reference spec")
        _check_no_commercial_markers(reference.get("result"), "Open-source reference result")
    if source == OFFLINE and (require_open_source or upstream_files is not None):
        _verify_declared_upstream_noncommercial(
            reference["spec"], upstream_files, require_files=require_open_source
        )
        _verify_declared_upstream_noncommercial(
            candidate["spec"], upstream_files, require_files=require_open_source
        )
    ref_contract = build_pairing_contract(reference["spec"], reference.get("result"), upstream_files=upstream_files)
    cand_contract = build_pairing_contract(candidate["spec"], candidate.get("result"), upstream_files=upstream_files)
    if "pairing_contract" in reference and reference["pairing_contract"] is not None:
        validate_pairing_contract(reference["pairing_contract"], ref_contract)
    if "pairing_contract" in candidate and candidate["pairing_contract"] is not None:
        validate_pairing_contract(candidate["pairing_contract"], cand_contract)
    validate_pairing_contract(cand_contract, ref_contract)

    digest = fingerprint(reference["spec"])
    if fingerprint(candidate["spec"]) != digest:
        raise ValueError("Mismatched physical specs")
    if (candidate["result"].get("backend_id") == "l1_femwell" or
            reference["result"].get("backend_id") == "l1_femwell"):
        _same_fde_walls(_verified_fde_walls(candidate), _verified_fde_walls(reference))
    ref, right = reference_measurements(
        reference, source, upstream_files=upstream_files, require_open_source=require_open_source
    )
    proxy, left = measurements(
        candidate, L1, upstream_files=upstream_files, require_open_source=require_open_source
    )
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


def _expected_metrics_for_case(spec):
    """Derive expected calibration metrics for a case so rejected cases count against their own metrics."""
    if not isinstance(spec, dict):
        return []
    metrics = []
    goals = spec.get("goals_v2")
    if isinstance(goals, list):
        for goal in goals:
            if isinstance(goal, dict):
                m = goal.get("metric")
                if isinstance(m, str) and m.strip() and m not in metrics:
                    metrics.append(m)
    if spec.get("device_pack") == "mmi_splitter":
        for extra in ("modal_total_transmission_min", "modal_excess_loss_max_db"):
            if extra not in metrics:
                metrics.append(extra)
    if spec.get("engine") == "heat" and "peak_delta_t_k" not in metrics:
        metrics.append("peak_delta_t_k")
    return sorted(metrics)


def summarize_pairs(pairs, rejected_cases=None):
    """Aggregate paired absolute errors and independent metric-level / group-level rejection rates."""
    rejected = rejected_cases or {}
    group_paired_counts = {}
    group_rejected_counts = {}
    metric_paired_cases = {}
    metric_rejected_cases = {}
    metric_samples = {}
    metric_units = {}

    for _name, pair in sorted(pairs.items()):
        pack = pair.get("device_pack") or (pair.get("pairing_contract") or {}).get("device_pack") or "unknown"
        stack = pair.get("stack_id") or (pair.get("pairing_contract") or {}).get("stack_id") or "soi_220nm"
        gkey = (pack, stack)
        group_paired_counts[gkey] = group_paired_counts.get(gkey, 0) + 1
        seen_in_case = set()
        for err in pair.get("errors") or ():
            mkey = (pack, stack, err["metric"])
            val = err["abs_err"] if "abs_err" in err else err["absolute_error"]
            metric_samples.setdefault(mkey, []).append(float(val))
            metric_units[mkey] = err.get("unit") or _metric_unit(err["metric"])
            seen_in_case.add(mkey)
        for mkey in seen_in_case:
            metric_paired_cases[mkey] = metric_paired_cases.get(mkey, 0) + 1

    for _name, info in sorted(rejected.items()):
        pack = info.get("device_pack") or "unknown"
        stack = info.get("stack_id") or "soi_220nm"
        gkey = (pack, stack)
        group_rejected_counts[gkey] = group_rejected_counts.get(gkey, 0) + 1
        case_metrics = info.get("metrics")
        if isinstance(case_metrics, (list, tuple)) and case_metrics:
            for metric in sorted(set(case_metrics)):
                mkey = (pack, stack, metric)
                metric_rejected_cases[mkey] = metric_rejected_cases.get(mkey, 0) + 1
        else:
            mkey = (pack, stack, None)
            metric_rejected_cases[mkey] = metric_rejected_cases.get(mkey, 0) + 1

    all_groups = sorted(set(group_paired_counts) | set(group_rejected_counts))
    by_pack_stack = []
    for pack, stack in all_groups:
        n_paired = group_paired_counts.get((pack, stack), 0)
        n_rej = group_rejected_counts.get((pack, stack), 0)
        total = n_paired + n_rej
        by_pack_stack.append(dict(
            device_pack=pack,
            stack_id=stack,
            paired_cases=n_paired,
            rejected_cases=n_rej,
            total_cases=total,
            rejection_rate=(n_rej / total) if total else 0.0,
        ))

    all_metric_keys = sorted(
        set(metric_samples) | set(metric_rejected_cases),
        key=lambda k: (k[0], k[1], "" if k[2] is None else k[2]),
    )
    by_pack_stack_metric = []
    for pack, stack, metric in all_metric_keys:
        vals = sorted(metric_samples.get((pack, stack, metric), ()))
        n_paired_m = metric_paired_cases.get((pack, stack, metric), 0)
        n_rej_m = metric_rejected_cases.get((pack, stack, metric), 0)
        total_m = n_paired_m + n_rej_m
        rate_m = (n_rej_m / total_m) if total_m else 0.0
        if vals:
            by_pack_stack_metric.append(dict(
                device_pack=pack,
                stack_id=stack,
                metric=metric,
                unit=metric_units[(pack, stack, metric)],
                count=len(vals),
                median_abs_err=_percentile(vals, 50.0),
                p95_abs_err=_percentile(vals, 95.0),
                max_abs_err=float(vals[-1]),
                paired_cases=n_paired_m,
                rejected_cases=n_rej_m,
                total_cases=total_m,
                rejection_rate=rate_m,
            ))
        else:
            by_pack_stack_metric.append(dict(
                device_pack=pack,
                stack_id=stack,
                metric=metric,
                unit=_metric_unit(metric) if isinstance(metric, str) else None,
                count=0,
                median_abs_err=None,
                p95_abs_err=None,
                max_abs_err=None,
                paired_cases=n_paired_m,
                rejected_cases=n_rej_m,
                total_cases=total_m,
                rejection_rate=rate_m,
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
        pairing_contract=build_pairing_contract(spec, attached, upstream_files=upstream_files),
        numerical_settings=extract_numerical_settings(spec, attached),
    )


def _verify_offline_artifact_noncommercial(local_path, role):
    if role == "temperature_map":
        meta = read_thermal_mat(local_path).get("metadata") or {}
    elif role == "sparam_compact_model":
        meta = parse_sparam(local_path.read_text(encoding="utf-8")).get("metadata") or {}
    else:
        return
    _check_no_commercial_markers(meta, f"Upstream {role} artifact '{local_path.name}'")
    prov = meta.get("provenance")
    backend = meta.get("backend_id")
    tier = meta.get("fidelity_tier")
    if not all(isinstance(v, str) and v.strip() for v in (prov, backend, tier)):
        raise ValueError(
            f"Upstream {role} artifact '{local_path.name}' missing required non-commercial provenance, backend_id, or fidelity_tier"
        )
    if prov == "analytic-demo":
        if tier != "L0_analytic" or backend != "l0_analytic":
            raise ValueError(
                f"Upstream {role} artifact '{local_path.name}' has contradictory analytic-demo tier/backend ({tier}, {backend})"
            )
    elif prov == "open-numerical":
        if tier != L1 or not backend.startswith("l1_"):
            raise ValueError(
                f"Upstream {role} artifact '{local_path.name}' has contradictory open-numerical tier/backend ({tier}, {backend})"
            )
    else:
        raise ValueError(f"Upstream {role} artifact '{local_path.name}' has non-open provenance '{prov}'")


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
    cal_meta = calibration_metadata(source)
    if "calibration_mode" in archive and archive["calibration_mode"] != cal_meta["calibration_mode"]:
        raise ValueError("Contradictory archive calibration_mode")
    if "commercial_dependency" in archive:
        cdep = archive["commercial_dependency"]
        if type(cdep) is not bool or cdep is not cal_meta["commercial_dependency"]:
            raise ValueError("Contradictory archive commercial_dependency")
    if source == OFFLINE:
        _check_no_commercial_markers(archive, "Offline reference archive")
    cases = archive["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Empty reference archive")

    pairs = {}
    rejected_cases = {}
    for name, ref in sorted(cases.items()):
        try:
            if not isinstance(ref, dict) or not isinstance(ref.get("spec"), dict) or not isinstance(ref.get("result"), dict):
                raise ValueError("Case record missing valid spec or result object")
            spec = deepcopy(ref["spec"])
            files = {}
            declared_upstream = spec.get("upstream_artifacts")
            if declared_upstream is not None and not isinstance(declared_upstream, list):
                raise ValueError("Case upstream_artifacts must be a list")
            for artifact in declared_upstream or ():
                if not isinstance(artifact, dict):
                    raise ValueError("Upstream artifact declaration must be an object")
                role = artifact.get("role")
                suffix_map = {"temperature_map": ".mat", "sparam_compact_model": ".sparam"}
                if not isinstance(role, str) or role not in suffix_map:
                    raise ValueError(f"Upstream artifact declaration missing or unsupported 'role': {role!r}")
                asset_id = artifact.get("asset_id")
                if not isinstance(asset_id, str) or not asset_id.strip():
                    raise ValueError("Upstream artifact declaration missing required 'asset_id'")
                suffix = suffix_map[role]
                digest = artifact.get("sha256")
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest.lower()):
                    raise ValueError("Unpinned reference input")
                local = (path.parent / (digest + suffix)).resolve()
                if local.parent != path.parent or sha256(local.read_bytes()).hexdigest() != digest:
                    raise ValueError("Reference artifact mismatch")
                if source == OFFLINE:
                    _verify_offline_artifact_noncommercial(local, role)
                files[asset_id] = local
            reference_measurements(ref, source, upstream_files=files, require_open_source=require_open_source)
            spec.update(execution_mode="demo", fidelity_tier=L1, max_cost_units=tier_cost(L1) * spec["max_trials"])
            spec.pop("solver_backend", None)
            if backends and spec["engine"] in backends:
                spec["solver_backend"] = backends[spec["engine"]]
            if spec.get("solver_backend") == "l1_femwell":
                spec["solver_settings"] = dict(spec.get("solver_settings") or {}, num_modes=2)
            spec["solver_backend"] = checked_spec(spec)[2]
            proxy = offline_run(spec, upstream_files=files)
            pairs[name] = compare(
                proxy, ref, source, upstream_files=files, require_open_source=require_open_source
            )
        except (ValueError, OSError) as exc:
            if not allow_case_rejections:
                raise
            raw_spec = ref.get("spec") if isinstance(ref, dict) else None
            ref_spec = raw_spec if isinstance(raw_spec, dict) else {}
            raw_src = ref_spec.get("project_source")
            src_obj = raw_src if isinstance(raw_src, dict) else {}
            pack = ref_spec.get("device_pack")
            stack = src_obj.get("stack_id")
            rejected_cases[name] = dict(
                device_pack=pack if isinstance(pack, str) and pack.strip() else "unknown",
                stack_id=stack if isinstance(stack, str) and stack.strip() else "soi_220nm",
                metrics=_expected_metrics_for_case(ref_spec),
                reason=f"{type(exc).__name__}: {exc}" if isinstance(exc, OSError) else str(exc),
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

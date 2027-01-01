"""MODE FDE passive cross-section eigenmode solver adapter (native lumapi + offline demo/L1)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..device_packs import STACKS, evaluate_surrogate
from ..solvers.registry import RegisteredAdapter
from .passive_common import (
    build_v2_result,
    load_upstream_artifacts,
    prepare_native_project,
    resolve_approved_mapping,
    resolve_trial_tuples,
    wavelength_grid,
)
from .runner import run_trials
from .telemetry import telemetry
from .thermal_map import read_thermal_mat

from ..guardrails import CATALOG, LIMITS, THERMAL, max_temp_cap_k, resolve_stack

_DN_DT_CORE = {k: v["dn_dt"] for k, v in STACKS.items()}
_DN_DT_CLAD = THERMAL["dn_dt_clad"]

_DEMO_ASSUMPTIONS = [
    "Offline analytic-demo FDE dispersion surrogate; not Lumerical MODE FDE or calibrated PDK data.",
    "Effective index, group index, TE polarization fraction, mode area, and bend radiation are synthetic analytic trends.",
]
_L1_ASSUMPTIONS = [
    "Open-numerical L1 scalar EIM/FDMS eigenmode solver (SciPy sparse eigsh); not vectorial Lumerical FDE.",
    "Requires mesh convergence and native vectorial FDE review before sign-off.",
]
_NATIVE_ASSUMPTIONS = [
    "Lumerical MODE FDE eigenmode extraction via lumapi; requires mesh and boundary-tail convergence review.",
]


def _scalar_real(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if hasattr(val, "tolist"):
        val = val.tolist()
    while isinstance(val, (list, tuple)) and val:
        val = val[0]
    if isinstance(val, complex):
        return float(val.real)
    return float(val)


def _scalar_complex(val: Any, default: complex = 0.0j) -> complex:
    if val is None:
        return default
    if hasattr(val, "tolist"):
        val = val.tolist()
    while isinstance(val, (list, tuple)) and val:
        val = val[0]
    return complex(val)


def _safe_getdata(app: Any, obj: str, prop: str) -> Any:
    if not callable(getattr(app, "getdata", None)):
        return None
    try:
        return app.getdata(obj, prop)
    except Exception:
        return None


def _boundary_tail_from_fields(app: Any, m_name: str) -> float | None:
    try:
        import numpy as np
    except ImportError:
        return None
    ex = _safe_getdata(app, m_name, "Ex")
    ey = _safe_getdata(app, m_name, "Ey")
    ez = _safe_getdata(app, m_name, "Ez")
    if ex is None or ey is None or ez is None:
        return None
    arr = np.squeeze(np.abs(np.asarray(ex)) ** 2 + np.abs(np.asarray(ey)) ** 2 + np.abs(np.asarray(ez)) ** 2)
    if arr.ndim != 2 or min(arr.shape) < 3:
        return None
    peak = float(np.max(arr))
    if not (math.isfinite(peak) and peak > 0.0):
        return None
    perim = max(float(np.max(arr[0, :])), float(np.max(arr[-1, :])), float(np.max(arr[:, 0])), float(np.max(arr[:, -1])))
    return max(0.0, min(1.0, perim / peak))


def _native_strip_walls_um(app: Any, region: str) -> dict[str, float]:
    read = getattr(app, "getnamed", None)
    if not callable(read):
        return {}
    try:
        def scalar(obj, prop):
            raw = read(obj, prop)
            if hasattr(raw, "tolist"):
                raw = raw.tolist()
            while isinstance(raw, (list, tuple)):
                if len(raw) != 1:
                    raise ValueError("ambiguous FDE domain readback")
                raw = raw[0]
            if type(raw) not in (int, float) or not math.isfinite(raw):
                raise ValueError("missing FDE domain readback")
            return float(raw)
        x, z = scalar(region, "x"), scalar(region, "z")
        x_span, z_span = scalar(region, "x span"), scalar(region, "z span")
        core_x = scalar("core", "x")
        core_z_min, core_z_max = scalar("core", "z min"), scalar("core", "z max")
        if x_span <= 0 or z_span <= 0 or core_z_min >= core_z_max or scalar("core", "x span") <= 0:
            raise ValueError("incomplete FDE domain readback")
        core_z = (core_z_min + core_z_max) / 2
        return dict(fde_x_min_um=(x - x_span / 2 - core_x) * 1e6,
                    fde_x_max_um=(x + x_span / 2 - core_x) * 1e6,
                    fde_z_min_um=(z - z_span / 2 - core_z) * 1e6,
                    fde_z_max_um=(z + z_span / 2 - core_z) * 1e6)
    except Exception:
        return {}


def _extract_native_fde(app: Any, spec: dict[str, Any], region: str, wavelengths_nm: list[float]) -> dict[str, Any]:
    wl_mid = wavelengths_nm[len(wavelengths_nm) // 2]
    if callable(getattr(app, "setnamed", None)):
        app.setnamed(region, "wavelength", wl_mid * 1e-9)
    if callable(getattr(app, "findmodes", None)):
        n_found = int(_scalar_real(app.findmodes(), 0.0))
        if n_found <= 0:
            raise ValueError(f"{region} findmodes() found 0 modes at {wl_mid:.3f} nm")
    else:
        n_found = int((spec.get("solver_settings") or {}).get("num_modes", 1))
    num_modes = min(n_found, int((spec.get("solver_settings") or {}).get("num_modes", 4)))

    mode_table: list[dict[str, Any]] = []
    neff_c: complex | None = None
    ng = 4.0
    loss_db_cm = 0.0
    te_frac = 0.96
    mode_area_um2 = 0.25
    boundary_tail = 1e-5
    eigen_res: float | None = None
    bend_loss_db = 0.0

    for m in range(1, num_modes + 1):
        m_name = f"{region}::data::mode{m}"
        raw_neff = _safe_getdata(app, m_name, "neff")
        if raw_neff is None:
            if m == 1:
                raise ValueError(f"{region} missing fundamental mode neff data ({m_name})")
            continue
        neff_m = _scalar_complex(raw_neff, complex("nan"))
        if not (math.isfinite(neff_m.real) and math.isfinite(neff_m.imag) and neff_m.real > 0.0):
            raise ValueError(f"{region} invalid mode neff for {m_name}: {neff_m!r}")
        raw_ov = _safe_getdata(app, m_name, "overlap")
        if raw_ov is not None:
            ov_m = _scalar_real(raw_ov, 0.99 if m == 1 else 0.05)
        else:
            te_m = _safe_getdata(app, m_name, "TE polarization fraction")
            ov_m = _scalar_real(te_m, 1.0 if m == 1 else 0.05)
        ov_m = max(0.0, min(1.0, ov_m))
        mode_table.append({"mode_index": m, "neff": float(neff_m.real), "overlap": ov_m})
        if m == 1:
            neff_c = neff_m
            ng = _scalar_real(_safe_getdata(app, m_name, "ng"), float(neff_c.real) * 1.55)
            # Lumerical FDE reports loss in dB/m -> convert to dB/cm
            loss_db_m = _scalar_real(_safe_getdata(app, m_name, "loss"), 0.0)
            loss_db_cm = loss_db_m / 100.0 if loss_db_m > 0 else abs(float(neff_c.imag)) * (4.0 * math.pi / (wl_mid * 1e-7)) * (10.0 / math.log(10.0))
            te_frac = max(0.0, min(1.0, _scalar_real(_safe_getdata(app, m_name, "TE polarization fraction"), 0.96)))
            raw_area = _safe_getdata(app, m_name, "mode effective area")
            if raw_area is None:
                raw_area = _safe_getdata(app, m_name, "effective area")
            area_m2 = _scalar_real(raw_area, 0.25e-12)
            mode_area_um2 = area_m2 * 1e12 if area_m2 < 1e-6 else area_m2
            raw_tail = _safe_getdata(app, m_name, "boundary_tail_fraction")
            if raw_tail is not None:
                boundary_tail = max(0.0, _scalar_real(raw_tail, 1e-5))
            else:
                computed_tail = _boundary_tail_from_fields(app, m_name)
                boundary_tail = computed_tail if computed_tail is not None else 1e-5
            raw_res = _safe_getdata(app, m_name, "eigen_residual")
            if raw_res is not None:
                val_res = _scalar_real(raw_res, math.nan)
                if math.isfinite(val_res) and val_res >= 0.0:
                    eigen_res = val_res
            bend_loss_db = max(0.0, _scalar_real(_safe_getdata(app, m_name, "bend_loss_db"), 0.0))

    if neff_c is None or not mode_table:
        raise ValueError(f"{region} extracted no valid eigenmodes")

    # Optional frequency sweep for dispersion ng when multi-point grid is given
    if len(wavelengths_nm) > 1 and callable(getattr(app, "frequencysweep", None)):
        if callable(getattr(app, "setanalysis", None)):
            app.setanalysis("wavelength", wavelengths_nm[0] * 1e-9)
            app.setanalysis("stop wavelength", wavelengths_nm[-1] * 1e-9)
            app.setanalysis("number of points", len(wavelengths_nm))
            app.setanalysis("track selected mode", 1)
            app.setanalysis("detailed dispersion calculation", 1)
        if callable(getattr(app, "selectmode", None)):
            app.selectmode(1)
        app.frequencysweep()
        raw_ng = _safe_getdata(app, "frequencysweep", "ng")
        if raw_ng is not None:
            ng = _scalar_real(raw_ng, ng)
        else:
            raw_vg = _safe_getdata(app, "frequencysweep", "vg")
            if raw_vg is not None:
                vg_list = raw_vg.ravel().tolist() if hasattr(raw_vg, "ravel") else [raw_vg]
                if vg_list:
                    vg_mid = abs(_scalar_real(vg_list[len(vg_list) // 2], 0.0))
                    if vg_mid > 1e3:
                        ng = 299792458.0 / vg_mid

    hybridization = max(0.0, min(1.0, 1.0 - abs(2.0 * te_frac - 1.0)))
    tel_kwargs: dict[str, Any] = {"boundary_tail_fraction": boundary_tail}
    if eigen_res is not None:
        tel_kwargs["eigen_residual"] = eigen_res
    parsed = telemetry(**tel_kwargs)
    actual_res: float | None = parsed.get("eigen_residual")
    extra_diag: list[str] = []
    if hybridization > 0.3:
        extra_diag.append(f"TE0-TM0 hybridization detected (hybridization_index={hybridization:.3f}, te_fraction={te_frac:.3f}).")
    if parsed.get("boundary_tail_fraction", 0.0) > CATALOG["mode_tail_limit"]:
        extra_diag.append(f"Boundary tail truncation warning (boundary_tail_fraction={parsed['boundary_tail_fraction']:.3e}).")

    domain = _native_strip_walls_um(app, region) if spec["device_pack"] == "strip_waveguide" else {}
    return {
        "ports": ["p1", "p2"],
        "s_by_wl": [],
        "mode_table": mode_table,
        "loss_breakdown": {"propagation_loss_db_cm": round(loss_db_cm, 6), "bend_loss_db": round(bend_loss_db, 6)},
        "fde_metrics": {
            **domain,
            "neff": round(float(neff_c.real), 6),
            "neff_real": round(float(neff_c.real), 6),
            "neff_imag": round(float(neff_c.imag), 9),
            "ng": round(float(ng), 6),
            "loss_db_cm": round(float(loss_db_cm), 6),
            "te_fraction": round(float(te_frac), 6),
            "mode_area_um2": round(float(mode_area_um2), 6),
            "bend_loss_db": round(float(bend_loss_db), 6),
            "hybridization_index": round(hybridization, 6),
            "boundary_tail_fraction": round(float(parsed.get("boundary_tail_fraction", boundary_tail)), 9),
        },
        "solver_telemetry": {
            "status": "converged" if (actual_res is not None and actual_res <= THERMAL["residual_limit"]) else "not_converged",
            "residual": actual_res,
            "diverged": False,
        },
        "extra_diagnosis": extra_diag,
    }


def _apply_thermal_map_to_fde(
    data: dict[str, Any],
    spec: dict[str, Any],
    trial_vals: dict[str, float],
    wl_mid_nm: float,
    tmap: dict[str, Any],
) -> None:
    """Apply imported HEAT .mat temperature map to MODE FDE metrics (thermo-optic delta_neff, optical P_pi, metal loss)."""
    meta = tmap["metadata"]
    stack_id = spec["project_source"].get("stack_id") or meta.get("stack_id") or "soi_220nm"
    stack = resolve_stack(spec) if spec["project_source"].get("stack_id") else STACKS.get(stack_id, STACKS["soi_220nm"])
    t_k = tmap["T_K"]
    core_mask = tmap["core_mask"]
    domain_mask = tmap["domain_mask"]
    ambient_k = float(tmap["min_k"])

    core_w = sum(core_mask[j][i] for j in range(len(t_k)) for i in range(len(t_k[0])))
    if core_w > 0.0:
        dt_core_base = sum((t_k[j][i] - ambient_k) * core_mask[j][i] for j in range(len(t_k)) for i in range(len(t_k[0]))) / core_w
    else:
        dt_core_base = float(meta.get("delta_t_core_k", 0.0))

    clad_w = 0.0
    clad_sum = 0.0
    for j in range(len(t_k)):
        for i in range(len(t_k[0])):
            w = max(0.0, domain_mask[j][i] - core_mask[j][i])
            if w > 0.0:
                clad_w += w
                clad_sum += (t_k[j][i] - ambient_k) * w
    dt_clad_base = (clad_sum / clad_w) if clad_w > 0.0 else (0.5 * dt_core_base)

    base_power_mw = float(meta["fixed_drive_mw"])
    trial_power_mw = float(trial_vals.get("heater_power_mw", base_power_mw))
    scale = trial_power_mw / max(base_power_mw, 1e-12)
    dt_core = dt_core_base * scale
    dt_clad = dt_clad_base * scale

    fde = data.setdefault("fde_metrics", {})
    neff_cold = float(fde.get("neff", 2.44))
    n_core = float(stack["n_core_1550"])
    n_clad = float(stack["n_clad_1550"])
    gamma_core = max(0.25, min(0.92, (neff_cold * neff_cold - n_clad * n_clad) / max(0.1, n_core * n_core - n_clad * n_clad)))
    dn_dt_core = float(stack["dn_dt"])
    delta_neff = gamma_core * dn_dt_core * dt_core + (1.0 - gamma_core) * _DN_DT_CLAD * dt_clad
    neff_hot = neff_cold + delta_neff

    heater_len_um = float(trial_vals.get("heater_length_um", trial_vals.get("length", meta.get("heater_length_um", 200.0))))
    optical_p_pi_mw = (
        trial_power_mw * ((wl_mid_nm * 1e-3) / (2.0 * abs(delta_neff) * heater_len_um))
        if abs(delta_neff) > 1e-12 and trial_power_mw > 0.0
        else 0.0
    )

    # Metal heater proximity evanescent absorption loss (dB/cm) vs cladding separation.
    clad_um = float(trial_vals.get("cladding_thickness_um", meta.get("cladding_thickness_um", 1.0)))
    builder_hint = str(meta.get("builder_id") or spec["project_source"].get("builder_id") or "")
    if builder_hint == "doped_si_heater":
        metal_loss_db_cm = 0.8
    else:
        gamma_clad = (2.0 * math.pi / (wl_mid_nm * 1e-3)) * math.sqrt(max(0.05, neff_hot * neff_hot - n_clad * n_clad))
        gap_um = max(0.05, clad_um - 0.235)
        metal_loss_db_cm = 850.0 * math.exp(-2.0 * gamma_clad * gap_um)

    base_loss = float(fde.get("loss_db_cm", 0.0))
    total_loss = base_loss + metal_loss_db_cm
    fde["neff"] = round(neff_hot, 6)
    fde["neff_real"] = round(neff_hot, 6)
    fde["delta_neff"] = round(delta_neff, 8)
    fde["delta_t_core_k"] = round(dt_core, 6)
    fde["optical_p_pi_mw"] = round(optical_p_pi_mw, 6)
    fde["p_pi_mw"] = round(optical_p_pi_mw, 6)
    fde["metal_absorption_loss_db_cm"] = round(metal_loss_db_cm, 6)
    fde["loss_db_cm"] = round(total_loss, 6)
    if data.get("mode_table"):
        data["mode_table"][0]["neff"] = round(neff_hot, 6)
    lb = data.setdefault("loss_breakdown", {})
    lb["metal_absorption_loss_db_cm"] = round(metal_loss_db_cm, 6)
    lb["propagation_loss_db_cm"] = round(total_loss, 6)
    if metal_loss_db_cm > 1.0:
        data.setdefault("extra_diagnosis", []).append(
            f"Metal heater proximity absorption is high ({metal_loss_db_cm:.2f} dB/cm at cladding_thickness_um={clad_um:.2f}); increase oxide cladding >= 0.9 um."
        )


class ModeFDESolverAdapter(RegisteredAdapter):
    """Universal v2 MODE FDE adapter supporting native lumapi and offline demo/L1 execution."""

    engine = "mode_fde"

    def _solve(
        self,
        spec: dict[str, Any],
        *,
        dispatch,
        progress=lambda _msg: None,
        delay: float = 0.0,
        source: Path | None = None,
        work_dir: Path | None = None,
        api: Any = None,
        approved: dict[str, tuple[str, str, str]] | None = None,
        cancelled=lambda: False,
        emit_sparam: bool = False,
        upstream_files: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        wls = wavelength_grid(spec)
        wl_mid = wls[len(wls) // 2]

        upstream = load_upstream_artifacts(spec, work_dir=work_dir, upstream_files=upstream_files)
        tmap_entry = next((u for u in upstream if u["role"] == "temperature_map"), None)
        tmap = read_thermal_mat(tmap_entry["path"]) if tmap_entry is not None else None
        extra_assumptions = (
            [f"Imported upstream HEAT temperature_map asset '{tmap_entry['asset_id']}' (sha256={tmap_entry['sha256'][:12]}...) with explicit SI coordinate verification."]
            if tmap_entry is not None
            else []
        )

        def with_thermal_evidence(result):
            if tmap is not None:
                result["thermal_summary"] = {
                    "min_k": round(float(tmap["min_k"]), 4),
                    "max_k": round(float(tmap["max_k"]), 4),
                    "domain_ok": (tmap["metadata"].get("domain_ok") is True
                                  and float(tmap["max_k"]) <= max_temp_cap_k(spec)),
                }
            return result

        def offline(use_l1: bool):
            tuples, nominals = resolve_trial_tuples(spec)
            trial_outputs = []
            for idx, (cid, kid, vals) in enumerate(tuples, 1):
                if cancelled():
                    raise InterruptedError("Cancelled")
                progress(f"FDE trial {idx}/{len(tuples)}: {cid} ({kid})")
                # Map thermal_phase_shifter waveguide_width_um -> width (nm) for FDE cross-section surrogate.
                surrogate_vals = dict(vals)
                if "waveguide_width_um" in vals and "width" not in vals:
                    surrogate_vals["width"] = float(vals["waveguide_width_um"]) * 1000.0
                data = evaluate_surrogate(spec, surrogate_vals, wls, use_l1_scipy=use_l1, nominal_values=nominals.get(cid))
                # FDE cross-section solver reports modal properties rather than 3D S-matrix unless explicitly needed
                data["s_by_wl"] = []
                if tmap is not None:
                    _apply_thermal_map_to_fde(data, spec, vals, wl_mid, tmap)
                trial_outputs.append((cid, kid, data))
            res = build_v2_result(
                spec,
                solver_adapter="mode_fde_l1_fdms" if use_l1 else "mode_fde_analytic_demo",
                trial_outputs=trial_outputs,
                assumptions=(_L1_ASSUMPTIONS if use_l1 else _DEMO_ASSUMPTIONS) + extra_assumptions,
                work_dir=work_dir,
                emit_sparam=emit_sparam,
            )
            return with_thermal_evidence(res)

        # Native Lumerical MODE FDE path
        def native():
            if work_dir is None:
                raise ValueError("work_dir is required for native mode_fde execution")
            use_api = api if api is not None else self.api
            mapping = resolve_approved_mapping(spec, approved if approved is not None else self.approved)
            project_path, region = prepare_native_project(spec, source, Path(work_dir), api=use_api)
            tuples, _ = resolve_trial_tuples(spec)
            vals_by_key = {(cid, kid): vals for cid, kid, vals in tuples}

            def solve_one(app: Any, cid: str, kid: str) -> dict[str, Any]:
                progress(f"Native MODE FDE solve: {cid} ({kid})")
                if tmap_entry is not None and callable(getattr(app, "addtemperature", None)) and callable(getattr(app, "importdataset", None)):
                    app.addtemperature()
                    app.importdataset(str(tmap_entry["path"]))
                data = _extract_native_fde(app, spec, region, wls)
                if tmap is not None:
                    _apply_thermal_map_to_fde(data, spec, vals_by_key[(cid, kid)], wl_mid, tmap)
                return data

            raw = run_trials(
                spec,
                project_path,
                Path(work_dir),
                approved=mapping,
                region=region,
                solve=solve_one,
                api=use_api,
                cancelled=cancelled,
            )
            trial_outputs = [(cid, kid, data) for (cid, kid, _), data in zip(tuples, raw)]
            res = build_v2_result(
                spec,
                solver_adapter="mode_fde_lumerical",
                trial_outputs=trial_outputs,
                assumptions=_NATIVE_ASSUMPTIONS + extra_assumptions,
                work_dir=work_dir,
                emit_sparam=emit_sparam,
            )
            return with_thermal_evidence(res)

        return dispatch(offline, native)

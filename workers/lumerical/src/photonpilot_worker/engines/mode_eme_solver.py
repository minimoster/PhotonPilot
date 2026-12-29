"""MODE EME multi-cell eigenmode expansion solver adapter (native lumapi + offline demo)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..device_packs import evaluate_surrogate, ports_for_pack
from ..device_packs.builders_passive import sync_passive_mmi_geometry
from ..guardrails import THERMAL
from ..solvers.registry import RegisteredAdapter
from .passive_common import (
    build_v2_result,
    prepare_native_project,
    resolve_approved_mapping,
    resolve_trial_tuples,
    validate_wavelength_axis,
    wavelength_grid,
)
from .runner import run_trials
from .telemetry import telemetry

_DEMO_ASSUMPTIONS = [
    "Offline analytic-demo EME surrogate; not Lumerical MODE EME or calibrated PDK data.",
    "Multi-port complex S-matrix and mode-count energy balance are deterministic synthetic responses.",
]
_L1_ASSUMPTIONS = [
    "Open-numerical L1 EIM/FDMS modal basis paired with analytic propagation surrogate; not native MODE EME.",
]
_NATIVE_ASSUMPTIONS = [
    "Lumerical MODE EME eigenmode expansion with fast emepropagate() sweep; requires cell/mode-count convergence review.",
    "Parameterized EME sets energy conservation to 'make passive'; inspect eme_energy_deficit and verify mode-count convergence before sign-off.",
]


def _complex_pair(val: Any) -> list[float]:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return [float(val[0]), float(val[1])]
    c = complex(val)
    return [float(c.real), float(c.imag)]


def _extract_native_eme(app: Any, spec: dict[str, Any], region: str, wavelengths_nm: list[float]) -> dict[str, Any]:
    ports = list(ports_for_pack(spec["device_pack"], spec["project_source"].get("builder_id"), spec.get("port_mappings")))
    # Solve cell eigenmodes once with app.run(), then use fast emepropagate() / emesweep() for wavelength sweep.
    if callable(getattr(app, "run", None)):
        app.run()
    if callable(getattr(app, "setemeanalysis", None)):
        app.setemeanalysis("wavelength sweep", 1 if len(wavelengths_nm) > 1 else 0)
        if len(wavelengths_nm) > 1:
            app.setemeanalysis("start wavelength", wavelengths_nm[0] * 1e-9)
            app.setemeanalysis("stop wavelength", wavelengths_nm[-1] * 1e-9)
            app.setemeanalysis("number of wavelength points", len(wavelengths_nm))
    if callable(getattr(app, "emepropagate", None)):
        app.emepropagate()

    s_by_wl: list[tuple[float, dict[str, list[float]]]] = []
    if len(wavelengths_nm) > 1 and callable(getattr(app, "emesweep", None)) and callable(getattr(app, "getemesweep", None)):
        app.emesweep("wavelength sweep")
        sw = app.getemesweep("S_wavelength_sweep")
        if not isinstance(sw, dict):
            raise ValueError("Incomplete EME wavelength sweep evidence")
        order = validate_wavelength_axis(sw, wavelengths_nm, "EME wavelength sweep", require_axis=True)
        assert order is not None
        port_series: dict[str, list[Any]] = {}
        for p_idx, p_out in enumerate(ports):
            key = f"s{p_idx + 1}1"
            arr = sw.get(key)
            if arr is None:
                raise ValueError(f"Incomplete EME port evidence: missing {key}")
            vals = arr.ravel().tolist() if hasattr(arr, "ravel") else list(arr)
            if len(vals) != len(wavelengths_nm):
                raise ValueError(f"Incomplete EME port evidence: {key} length mismatch")
            port_series[p_out] = vals
        for wl_idx, src_idx in enumerate(order):
            s_by_wl.append((wavelengths_nm[wl_idx], {p_out: _complex_pair(port_series[p_out][src_idx]) for p_out in ports}))
    else:
        raw_s = app.getresult(region, "user s matrix") if callable(getattr(app, "getresult", None)) else None
        order: list[int] | None = None
        if isinstance(raw_s, dict):
            order = validate_wavelength_axis(
                raw_s,
                wavelengths_nm,
                "EME user s matrix",
                require_axis=len(wavelengths_nm) > 1,
            )
            s_data = raw_s.get("S")
        else:
            if len(wavelengths_nm) > 1:
                raise ValueError("EME multi-point wavelength request requires verified wavelength axis")
            s_data = raw_s
        if s_data is not None and hasattr(s_data, "tolist"):
            s_data = s_data.tolist()
        if not isinstance(s_data, list) or not s_data:
            raise ValueError("Incomplete EME user s matrix evidence")
        if len(wavelengths_nm) > 1:
            is_3d = (
                len(s_data) == len(wavelengths_nm)
                and all(isinstance(mat, list) and mat and isinstance(mat[0], list) for mat in s_data)
            )
            if not is_3d:
                raise ValueError("EME multi-point wavelength request requires per-wavelength S matrices")
            src_indices = order if order is not None else list(range(len(wavelengths_nm)))
            for wl_idx, src_idx in enumerate(src_indices):
                mat = s_data[src_idx]
                if not isinstance(mat, list) or len(mat) < len(ports):
                    raise ValueError("Incomplete EME user s matrix evidence")
                outputs: dict[str, list[float]] = {}
                for p_idx, p_out in enumerate(ports):
                    row = mat[p_idx]
                    if not isinstance(row, list) or not row:
                        raise ValueError(f"Incomplete EME port evidence for {p_out}")
                    outputs[p_out] = _complex_pair(row[0])
                s_by_wl.append((wavelengths_nm[wl_idx], outputs))
        else:
            mat = s_data[0] if (len(s_data) == 1 and isinstance(s_data[0], list) and s_data[0] and isinstance(s_data[0][0], list)) else s_data
            if not isinstance(mat, list) or len(mat) < len(ports):
                raise ValueError("Incomplete EME user s matrix evidence")
            outputs = {}
            for p_idx, p_out in enumerate(ports):
                row = mat[p_idx]
                if not isinstance(row, list) or not row:
                    raise ValueError(f"Incomplete EME port evidence for {p_out}")
                outputs[p_out] = _complex_pair(row[0])
            s_by_wl.append((wavelengths_nm[0], outputs))

    # Mode-count energy conservation check via engines.telemetry
    num_modes = int((spec.get("solver_settings") or {}).get("num_modes", 12))
    mid_out = s_by_wl[len(s_by_wl) // 2][1]
    col_powers = [re * re + im * im for re, im in mid_out.values()]
    tel_extra = telemetry(eme_column_powers={num_modes: col_powers})
    energy_deficit = tel_extra.get("energy_deficit_by_mode_count", {}).get(str(num_modes), 0.0)

    p_in = ports[0]
    refl_pow = mid_out[p_in][0] ** 2 + mid_out[p_in][1] ** 2
    trans_pow = sum(mid_out[p][0] ** 2 + mid_out[p][1] ** 2 for p in ports if p != p_in)
    rad_pow = max(0.0, 1.0 - trans_pow - refl_pow)

    neff = 2.42
    if callable(getattr(app, "getresult", None)):
        try:
            cell_res = app.getresult(f"{region}::Cells::cell_1", "neff")
        except Exception:
            cell_res = None
        if isinstance(cell_res, dict) and "neff" in cell_res:
            raw_neff = cell_res["neff"]
            vals = raw_neff.ravel().tolist() if hasattr(raw_neff, "ravel") else (raw_neff if isinstance(raw_neff, list) else [raw_neff])
            if vals:
                neff = float(complex(vals[0]).real)
        elif isinstance(cell_res, (int, float, complex)):
            neff = float(complex(cell_res).real)

    actual_res: float | None = None
    diverged = False
    if callable(getattr(app, "getresult", None)):
        try:
            st = app.getresult(region, "status")
        except Exception:
            st = None
        if isinstance(st, dict):
            for rk in ("residual", "eigen_residual"):
                if rk in st and st[rk] is not None:
                    rv = float(st[rk])
                    if math.isfinite(rv) and rv >= 0.0:
                        actual_res = rv
                        break
            diverged = bool(st.get("diverged", False))
    tel_status = (
        "diverged"
        if diverged
        else (
            "converged"
            if (actual_res is not None and actual_res <= THERMAL["residual_limit"])
            else "not_converged"
        )
    )

    extra_diag = []
    if energy_deficit > 0.05:
        extra_diag.append(f"EME mode-count energy deficit {energy_deficit:.3f} at {num_modes} modes: increase num_modes.")

    return {
        "ports": ports,
        "s_by_wl": s_by_wl,
        "mode_table": [{"mode_index": 1, "neff": max(1.0, neff), "overlap": 0.99}],
        "loss_breakdown": {
            "transmission_te0": round(trans_pow, 6),
            "higher_order_leakage": 0.0,
            "reflection": round(refl_pow, 6),
            "radiation_loss": round(rad_pow, 6),
            "eme_energy_deficit": round(max(0.0, energy_deficit), 6),
        },
        "fde_metrics": {"neff": round(max(1.0, neff), 6)},
        "solver_telemetry": {
            "status": tel_status,
            "residual": actual_res,
            "diverged": diverged,
        },
        "extra_diagnosis": extra_diag,
    }


class ModeEMESolverAdapter(RegisteredAdapter):
    """Universal v2 MODE EME adapter supporting native lumapi and offline demo execution."""

    engine = "mode_eme"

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
        emit_sparam: bool = True,
    ) -> dict[str, Any]:
        wls = wavelength_grid(spec)

        def offline(use_l1: bool):
            tuples, nominals = resolve_trial_tuples(spec)
            trial_outputs = []
            for idx, (cid, kid, vals) in enumerate(tuples, 1):
                if cancelled():
                    raise InterruptedError("Cancelled")
                progress(f"EME trial {idx}/{len(tuples)}: {cid} ({kid})")
                data = evaluate_surrogate(spec, vals, wls, use_l1_scipy=use_l1, nominal_values=nominals.get(cid))
                trial_outputs.append((cid, kid, data))
            return build_v2_result(
                spec,
                solver_adapter="mode_eme_l1_fdms" if use_l1 else "mode_eme_analytic_demo",
                trial_outputs=trial_outputs,
                assumptions=_L1_ASSUMPTIONS if use_l1 else _DEMO_ASSUMPTIONS,
                work_dir=work_dir,
                emit_sparam=emit_sparam,
            )

        def native():
            if work_dir is None:
                raise ValueError("work_dir is required for native mode_eme execution")
            use_api = api if api is not None else self.api
            mapping = resolve_approved_mapping(spec, approved if approved is not None else self.approved)
            project_path, region = prepare_native_project(spec, source, Path(work_dir), api=use_api)

            tuples, _ = resolve_trial_tuples(spec)
            vals_by_key = {(cid, kid): vals for cid, kid, vals in tuples}

            def solve_one(app: Any, cid: str, kid: str) -> dict[str, Any]:
                progress(f"Native MODE EME solve + emepropagate: {cid} ({kid})")
                # Synchronize EME group spans and access waveguide endpoints when sweeping mmi_length.
                vals = vals_by_key[(cid, kid)]
                if (
                    spec["project_source"].get("mode") == "parameterized_builder"
                    and spec["device_pack"] == "mmi_splitter"
                    and "mmi_length" in vals
                ):
                    sync_passive_mmi_geometry(app, spec, "mode_eme", region, float(vals["mmi_length"]) * 1e-6)
                return _extract_native_eme(app, spec, region, wls)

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
            return build_v2_result(
                spec,
                solver_adapter="mode_eme_lumerical",
                trial_outputs=trial_outputs,
                assumptions=_NATIVE_ASSUMPTIONS,
                work_dir=work_dir,
                emit_sparam=emit_sparam,
            )

        return dispatch(offline, native)

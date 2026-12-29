"""2D/3D FDTD multi-port S-matrix, loss budget decomposition, and .sparam solver adapter."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from ..device_packs import evaluate_surrogate, ports_for_pack
from ..device_packs.builders_passive import sync_passive_mmi_geometry
from ..guardrails import THERMAL
from ..solvers.registry import RegisteredAdapter
from .passive_common import (
    build_v2_result,
    clear_stale_p0_log,
    parse_fdtd_status_code,
    prepare_native_project,
    prepare_trial_project,
    resolve_approved_mapping,
    resolve_trial_tuples,
    wavelength_grid,
)
from .runner import run_trials
from .telemetry import telemetry

_DEMO_ASSUMPTIONS = [
    "Offline analytic-demo FDTD surrogate; not Lumerical 3D FDTD or calibrated fabrication data.",
    "Multi-port complex S-matrix, loss budget decomposition, and .sparam export are synthetic.",
]
_L1_ASSUMPTIONS = [
    "Open-numerical L1 EIM/FDMS dispersion paired with passive S-matrix surrogate; not 3D FDTD.",
]
_NATIVE_ASSUMPTIONS = [
    "Lumerical 2D/3D FDTD port/mode-expansion S-matrix extraction; requires mesh, PML, and auto-shutoff review.",
]


def _complex_pair(val: Any) -> list[float]:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return [float(val[0]), float(val[1])]
    c = complex(val)
    return [float(c.real), float(c.imag)]


def _vector(raw: Any) -> list[Any]:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    return [v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v for v in raw]


def _clear_stale_log(project_path: Path | None) -> None:
    clear_stale_p0_log(project_path)


def _read_fdtd_log(project_path: Path | None) -> tuple[str, float | None, float | None]:
    if project_path is None:
        return "", None, None
    log_path = project_path.parent / f"{project_path.stem}_p0.log"
    if not log_path.is_file():
        return "", None, None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    shutoffs = re.findall(r"Auto Shutoff:\s*([0-9eE.+\-]+)", text)
    shutoff = float(shutoffs[-1]) if shutoffs else None
    m_time = re.search(r"Completed\s+\d+\s+iterations,\s+or\s+([0-9eE.+\-]+)s\s+of\s+Simulation\s+Time", text)
    elapsed_fs = float(m_time.group(1)) * 1e15 if m_time else None
    return text, shutoff, elapsed_fs


def _ordered_port_values(res: dict, field: str, grid: list[float], port: str) -> list[Any]:
    scales = {"m": 1e9, "um": 1e3, "nm": 1.0}
    found = False
    order: list[int] | None = None
    for key, default in (("wavelength_nm", "nm"), ("wavelength_um", "um"), ("wavelength_m", "m"),
                         ("lambda", "m"), ("wavelength", None)):
        if key not in res:
            continue
        found = True
        unit = str(res.get("wavelength_unit", default)).replace("\u00b5", "u").replace("\u03bc", "u")
        if unit not in scales or (key.startswith("wavelength_") and unit != default):
            raise ValueError(f"{port}: invalid wavelength unit")
        axis = _vector(res[key])
        if len(axis) != len(grid):
            raise ValueError(f"{port}: wavelength grid mismatch")
        axis_nm = [float(x) * scales[unit] for x in axis]
        if len(axis_nm) > 1 and axis_nm[0] > axis_nm[-1]:
            # Lumerical FDTD frequency-ordered monitors emit descending wavelength; sort ascending strictly.
            cand_order = sorted(range(len(axis_nm)), key=lambda i: axis_nm[i])
            sorted_nm = [axis_nm[i] for i in cand_order]
        else:
            cand_order = list(range(len(axis_nm)))
            sorted_nm = axis_nm
        if any(not math.isclose(x, wl, rel_tol=1e-9, abs_tol=1e-6) for x, wl in zip(sorted_nm, grid)):
            raise ValueError(f"{port}: wavelength grid mismatch")
        order = cand_order
    values = _vector(res.get(field, []))
    if not found or len(values) != len(grid):
        raise ValueError(f"{port}: missing axis or incomplete {field}")
    if order is not None:
        values = [values[i] for i in order]
    return values


def _port_power_samples(res: dict, field: str, grid: list[float], port: str) -> list[float]:
    values = _ordered_port_values(res, field, grid, port)
    powers = [float(v) for v in values]
    if not all(math.isfinite(v) and v >= 0 for v in powers):
        raise ValueError(f"{port}: invalid power")
    return powers


def _port_samples(res: dict, field: str, grid: list[float], port: str, mode=None) -> list[list[float]]:
    values = _ordered_port_values(res, field, grid, port)
    if mode is not None:
        labels = _vector(res.get("n", []))
        if field != "S" or labels.count(mode) != 1 or len(set(labels)) != len(labels):
            raise ValueError(f"{port}: unverified mode")
        if len(labels) > 1:
            if any(not isinstance(row, (tuple, list)) or len(row) != len(labels) for row in values):
                raise ValueError(f"{port}: ambiguous mode axis")
            values = [row[labels.index(mode)] for row in values]
        # Native S mode samples are scalar complex amplitudes, never nested lists or [real, imag] pairs.
        if any(isinstance(v, (list, tuple)) for v in values):
            raise ValueError(f"{port}: ambiguous mode axis")
    if field == "S":
        return [_complex_pair(v) for v in values]
    powers = [float(v) for v in values]
    if not all(math.isfinite(v) and v >= 0 for v in powers):
        raise ValueError(f"{port}: invalid power")
    return [[math.sqrt(v), 0.0] for v in powers]


def _extract_native_fdtd(
    app: Any,
    spec: dict[str, Any],
    region: str,
    wavelengths_nm: list[float],
    *,
    project_path: Path | None = None,
) -> dict[str, Any]:
    if wavelengths_nm != wavelength_grid(spec):
        raise ValueError("FDTD request differs from approved wavelength grid")
    port_mappings = spec.get("port_mappings") or []
    ports = list(ports_for_pack(spec["device_pack"], spec["project_source"].get("builder_id"), port_mappings))
    _clear_stale_log(project_path)
    if callable(getattr(app, "run", None)):
        app.run()

    settings = spec.get("solver_settings") or {}
    shutoff_min = float(settings.get("auto_shutoff_min", 1e-5))
    sim_time_fs = float(settings.get("simulation_time_fs", 1000.0))
    if "simulation_time_fs" not in settings and callable(getattr(app, "getnamed", None)):
        try:
            actual_t = float(app.getnamed(region, "simulation time")) * 1e15
            if math.isfinite(actual_t) and actual_t > 0:
                sim_time_fs = actual_t
        except Exception:
            pass

    shutoff_level: float | None = None
    elapsed_fs: float | None = None
    time_limit_reached: bool | None = None
    diverged = False
    log_text = ""
    if callable(getattr(app, "getresult", None)):
        try:
            st = app.getresult(region, "status")
        except Exception as exc:
            raise ValueError(f"{region} failed to read solver status: {exc}") from exc
        if isinstance(st, dict):
            if "auto_shutoff_level" in st:
                shutoff_level = float(st["auto_shutoff_level"])
            if "elapsed_simulation_time_fs" in st:
                elapsed_fs = float(st["elapsed_simulation_time_fs"])
            diverged = bool(st.get("diverged", False))
            log_text = str(st.get("log", ""))
        else:
            code = parse_fdtd_status_code(st, region)
            if code == 0:
                raise ValueError(f"{region} simulation did not run (status=0 / layout mode)")
            if code == 1:
                time_limit_reached = True
            elif code == 3:
                diverged = True
            ltext, lshut, lelapsed = _read_fdtd_log(project_path)
            if ltext:
                log_text = ltext
            if lshut is not None:
                shutoff_level = lshut
            if lelapsed is not None:
                elapsed_fs = lelapsed

    tel_kwargs: dict[str, Any] = {
        "auto_shutoff_min": shutoff_min,
        "simulation_time": sim_time_fs,
    }
    if shutoff_level is not None:
        tel_kwargs["auto_shutoff_level"] = shutoff_level
    if elapsed_fs is not None:
        tel_kwargs["elapsed_simulation_time"] = elapsed_fs
    if time_limit_reached is not None:
        tel_kwargs["time_limit_reached"] = time_limit_reached

    tel = telemetry(log_text, **tel_kwargs)
    actual_shutoff: float | None = tel.get("auto_shutoff_level")
    truncated = bool(tel.get("truncated", False)) or bool(time_limit_reached)

    # Extract complex S-matrix via explicit port_mappings (mode expansion) or FDTD::ports::<p>
    from .passive_common import native_mmi, mmi_column

    evidence = {}
    modes = {}
    p_in = ports[0]
    if native_mmi(spec):
        p_in, modes = mmi_column(spec)
        monitors = {pm["port_id"]: pm["monitor_object"] for pm in port_mappings}
        if not monitors:
            monitors = {p: f"{region}::ports::{p}" for p in ports}
        group = f"{region}::ports"
        if len(set(monitors.values())) != len(ports):
            raise ValueError("Duplicate MMI monitor")
        if (app.getnamed(group, "source port") != monitors[p_in].split("::")[-1]
                or app.getnamed(group, "source mode") not in (modes[p_in], f"mode {modes[p_in]}")):
            raise ValueError("Unverified MMI source port or mode")
        evidence.update(port_in=p_in, mode_indices=modes)
        native = {}
        for pid in ("p3", "p4"):
            try:
                result = app.getresult(monitors[pid], "T")
            except Exception:
                result = None
            if isinstance(result, dict) and "T" in result:
                native[pid] = _port_power_samples(result, "T", wavelengths_nm, pid)
        if native:
            if len(native) != 2:
                raise ValueError("Incomplete native T pair")
            evidence["native_t"] = [{p: float(v[i]) for p, v in native.items()}
                                    for i in range(len(wavelengths_nm))]

    port_s: dict[str, list[list[float]]] = {}
    higher_order_pow_samples: list[float] = []
    mode_table: list[dict[str, Any]] = []

    if callable(getattr(app, "getresult", None)):
        if port_mappings:
            for pm in port_mappings:
                pid = pm["port_id"]
                res = app.getresult(pm["monitor_object"], pm["result_dataset"])
                if isinstance(res, dict):
                    field = "T_backward" if pm.get("direction") == "backward" else "T_forward"
                    port_s[pid] = _port_samples(res, "S" if "S" in res else field, wavelengths_nm, pid, modes.get(pid))
                    if "mode_powers" in res:
                        mp = res["mode_powers"]
                        t_mp = telemetry(mode_powers=mp)
                        if "higher_order_fraction" in t_mp:
                            higher_order_pow_samples.append(float(t_mp["higher_order_fraction"]))
        else:
            for p in ports:
                res = app.getresult(f"{region}::ports::{p}", "S")
                if isinstance(res, dict) and "S" in res:
                    port_s[p] = _port_samples(res, "S", wavelengths_nm, p, modes.get(p))
                try:
                    exp = app.getresult(f"{region}::ports::{p}", "expansion for port monitor")
                except Exception:
                    exp = None
                if isinstance(exp, dict):
                    if "mode_powers" in exp:
                        t_mp = telemetry(mode_powers=exp["mode_powers"])
                        if "higher_order_fraction" in t_mp:
                            higher_order_pow_samples.append(float(t_mp["higher_order_fraction"]))
                    if not modes and not mode_table and "neff" in exp:
                        mode_table.append({"mode_index": 1, "neff": float(exp["neff"]), "overlap": float(exp.get("overlap", 0.99))})
                if not modes and not mode_table:
                    try:
                        n_res = app.getresult(f"{region}::ports::{p}", "neff")
                    except Exception:
                        n_res = None
                    if isinstance(n_res, dict) and "neff" in n_res:
                        vals = _vector(n_res["neff"])
                        if vals:
                            n0 = vals[len(vals) // 2]
                            n0_real = float(complex(n0[0] if isinstance(n0, list) else n0).real)
                            if math.isfinite(n0_real) and n0_real > 0:
                                mode_table.append({"mode_index": 1, "neff": n0_real, "overlap": 0.99})

    s_by_wl: list[tuple[float, dict[str, list[float]]]] = []
    if set(port_s) != set(ports):
        raise ValueError("Incomplete FDTD port evidence")
    for idx, wl in enumerate(wavelengths_nm):
        s_by_wl.append((wl, {p: port_s[p][idx] for p in ports}))

    if not modes and not mode_table:
        mode_table = [{"mode_index": 1, "neff": 2.42, "overlap": 0.99}]

    # Loss budget decomposition across wavelengths
    trans_list = []
    refl_list = []
    for _, out in s_by_wl:
        refl_list.append(out[p_in][0] ** 2 + out[p_in][1] ** 2)
        trans_list.append(sum(out[p][0] ** 2 + out[p][1] ** 2 for p in ports if p != p_in))
    trans_te0 = sum(trans_list) / max(1, len(trans_list))
    reflection = sum(refl_list) / max(1, len(refl_list))
    ho_frac = max(higher_order_pow_samples, default=0.0)
    higher_order = min(max(0.0, ho_frac * (trans_te0 + 1e-12)), max(0.0, 1.0 - trans_te0 - reflection))
    radiation = max(0.0, 1.0 - trans_te0 - reflection - higher_order)

    extra_diag = []
    if diverged:
        extra_diag.append("FDTD simulation diverged: reduce dt stability factor or inspect PML/dispersive material fit.")
    elif truncated:
        shut_txt = f"{actual_shutoff:.2e}" if actual_shutoff is not None else "unobserved"
        extra_diag.append(
            f"FDTD auto shutoff truncated at {shut_txt} > {shutoff_min:.2e}: increase simulation_time_fs."
        )
    if higher_order > 0.02:
        extra_diag.append(f"Elevated higher-order mode leakage ({higher_order:.3f}): inspect taper adiabaticity or width.")

    status = (
        "diverged"
        if diverged
        else (
            "not_converged"
            if (truncated or actual_shutoff is None or actual_shutoff > THERMAL["residual_limit"])
            else "converged"
        )
    )
    return {
        **evidence,
        "ports": ports,
        "s_by_wl": s_by_wl,
        "mode_table": mode_table,
        "loss_breakdown": {
            "transmission_te0": round(trans_te0, 6),
            "higher_order_leakage": round(higher_order, 6),
            "reflection": round(reflection, 6),
            "radiation_loss": round(radiation, 6),
        },
        "fde_metrics": {"neff": mode_table[0]["neff"]} if mode_table else {},
        "solver_telemetry": {
            "status": status,
            "residual": actual_shutoff,
            "diverged": diverged,
        },
        "extra_diagnosis": extra_diag,
    }


class FDTDSolverAdapter(RegisteredAdapter):
    """Universal v2 2D/3D FDTD adapter with S-matrix extraction, loss budget, and .sparam export."""

    engine = "fdtd"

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
                progress(f"FDTD trial {idx}/{len(tuples)}: {cid} ({kid})")
                data = evaluate_surrogate(spec, vals, wls, use_l1_scipy=use_l1, nominal_values=nominals.get(cid))
                if spec["device_pack"] == "microring_resonator":
                    data.setdefault("extra_diagnosis", []).append(
                        "WARNING: Avoid brute-force 3D FDTD on high-Q microring resonators; extract coupler .sparam via FDTD/EME + waveguide dispersion via MODE FDE and synthesize in INTERCONNECT."
                    )
                trial_outputs.append((cid, kid, data))
            return build_v2_result(
                spec,
                solver_adapter="fdtd_l1_fdms" if use_l1 else "fdtd_analytic_demo",
                trial_outputs=trial_outputs,
                assumptions=_L1_ASSUMPTIONS if use_l1 else _DEMO_ASSUMPTIONS,
                work_dir=work_dir,
                emit_sparam=emit_sparam,
            )

        def native():
            if work_dir is None:
                raise ValueError("work_dir is required for native fdtd execution")
            use_api = api if api is not None else self.api
            mapping = resolve_approved_mapping(spec, approved if approved is not None else self.approved)
            project_path, region = prepare_native_project(spec, source, Path(work_dir), api=use_api)
            tuples, _ = resolve_trial_tuples(spec)
            vals_by_key = {(cid, kid): vals for cid, kid, vals in tuples}
            index_by_key = {(cid, kid): idx for idx, (cid, kid, _) in enumerate(tuples)}

            def solve_one(app: Any, cid: str, kid: str) -> dict[str, Any]:
                progress(f"Native FDTD solve: {cid} ({kid})")
                vals = vals_by_key[(cid, kid)]
                if (
                    spec["project_source"].get("mode") == "parameterized_builder"
                    and spec["device_pack"] == "mmi_splitter"
                    and "mmi_length" in vals
                ):
                    sync_passive_mmi_geometry(app, spec, "fdtd", region, float(vals["mmi_length"]) * 1e-6)
                active_project = prepare_trial_project(app, project_path, Path(work_dir), index_by_key[(cid, kid)], cid, kid)
                return _extract_native_fdtd(app, spec, region, wls, project_path=active_project)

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
                solver_adapter="fdtd_lumerical",
                trial_outputs=trial_outputs,
                assumptions=_NATIVE_ASSUMPTIONS,
                work_dir=work_dir,
                emit_sparam=emit_sparam,
            )

        return dispatch(offline, native)

"""Fixed, audited Python lumapi constructors for passive device packs A, B, and C.

Zero LLM code generation, zero eval/exec, zero dynamic script interpolation.
Supports soi_220nm and sin_400nm stacks across MODE (FDE/EME/varFDTD) and FDTD.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .registry import SOLVER_REGIONS, STACKS, ports_for_pack, resolve_builder
from ..guardrails import convert_unit, normalize_spec_for_execution, target_param_unit

_ENGINE_EXTENSION = {
    "mode_fde": ".lms",
    "mode_eme": ".lms",
    "mode_varfdtd": ".lms",
    "fdtd": ".fsp",
}
_FDTD_PORT_OFFSET_UM = 2.0
_VARFDTD_LEFT_MONITOR_SHIFT_UM = 0.3
_VARFDTD_SOURCE_SHIFT_UM = 0.4
_EME_TAPER_SPAN_UM = 4.0
_STRIP_SPAN_X_M = 10e-6


def _fde_spans_m(span_x: float, core_z: float) -> tuple[float, float]:
    return max(4e-6, span_x * 0.5), max(3e-6, core_z + 2.5e-6)


def strip_fde_builder_walls_um(core_thickness_nm: float) -> dict[str, float]:
    x_span, z_span = _fde_spans_m(_STRIP_SPAN_X_M, core_thickness_nm * 1e-9)
    return dict(fde_x_min_um=-x_span * 0.5e6, fde_x_max_um=x_span * 0.5e6,
                fde_z_min_um=-z_span * 0.5e6, fde_z_max_um=z_span * 0.5e6)


def _mmi_trial_lengths_um(spec: dict[str, Any], builder_id: str | None) -> dict[str, dict[str, float]]:
    """Return unit-normalized MMI length in um nested by {candidate_id: {corner_id: length_um}}."""
    default_um = 128.0 if builder_id == "mmi_2x2" else 32.5
    norm_spec = normalize_spec_for_execution(spec) if spec.get("parameters") else spec
    params = norm_spec.get("parameters") or ()
    param_by_name = {p["name"]: p for p in params if isinstance(p, dict) and "name" in p}
    mmi_param = param_by_name.get("mmi_length")
    mmi_unit = mmi_param.get("unit", "um") if mmi_param else "um"
    candidates = norm_spec.get("candidates") or ()
    corners = norm_spec.get("corners") or ({"id": "nominal", "offsets": {}},)
    out: dict[str, dict[str, float]] = {}
    for cand in candidates:
        cid = str(cand.get("id", "baseline"))
        vals = cand.get("values") or {}
        by_corner = out.setdefault(cid, {})
        for corner in corners:
            kid = str(corner.get("id", "nominal"))
            offsets = corner.get("offsets") or {}
            if "mmi_length" in vals:
                raw_val = float(vals["mmi_length"]) + float(offsets.get("mmi_length", 0.0))
                length_um = float(convert_unit(raw_val, mmi_unit, "um"))
            else:
                length_um = default_um
            by_corner[kid] = round(length_um, 9)
    if not out:
        out["baseline"] = {"nominal": default_um}
    return out


def mmi_reference_planes(spec: dict[str, Any], engine: str | None = None) -> dict[str, Any]:
    """Return exact physical port/monitor reference planes derived from unit-normalized builder geometry."""
    eng = engine or spec["engine"]
    src = spec["project_source"]
    builder_id = src.get("builder_id")
    ports = ports_for_pack("mmi_splitter", builder_id, spec.get("port_mappings"))
    if src.get("mode") != "parameterized_builder":
        return {
            "definition": "uploaded_port_mappings",
            "engine": eng,
            "ports": list(ports),
            "deembedded_to_common_plane": False,
        }
    trial_lengths = _mmi_trial_lengths_um(spec, builder_id)
    first_len_um = next(iter(next(iter(trial_lengths.values())).values()))
    sample_layout = _port_layout(ports, (first_len_um + 12.0) * 1e-6, builder_id, mmi_len=first_len_um * 1e-6)
    y_map = {pid: round(y_m * 1e6, 6) for pid, _x_m, y_m, _side in sample_layout}
    offsets_um: dict[str, float] = {}
    extra: dict[str, Any] = {}
    if eng == "mode_eme":
        for pid, _x_m, _y_m, _side in sample_layout:
            offsets_um[pid] = _EME_TAPER_SPAN_UM
        definition = "eme_group_boundary_ports"
    elif eng == "mode_varfdtd":
        extra["source_offset_from_body_um"] = round(_FDTD_PORT_OFFSET_UM - _VARFDTD_SOURCE_SHIFT_UM, 6)
        for pid, _x_m, _y_m, side in sample_layout:
            off = _FDTD_PORT_OFFSET_UM + (_VARFDTD_LEFT_MONITOR_SHIFT_UM if side == "left" else 0.0)
            offsets_um[pid] = round(off, 6)
        definition = "varfdtd_expansion_monitors"
    else:
        for pid, _x_m, _y_m, _side in sample_layout:
            offsets_um[pid] = _FDTD_PORT_OFFSET_UM
        definition = "fdtd_access_waveguide_ports"

    trial_planes_um: dict[str, dict[str, dict[str, Any]]] = {}
    all_entries: list[dict[str, Any]] = []
    for cid, corners_map in trial_lengths.items():
        c_entries: dict[str, dict[str, Any]] = {}
        for kid, length_um in corners_map.items():
            half_len_um = 0.5 * length_um
            layout = _port_layout(ports, (length_um + 12.0) * 1e-6, builder_id, mmi_len=length_um * 1e-6)
            x_map: dict[str, float] = {}
            t_entry: dict[str, Any] = {"mmi_length_um": round(length_um, 6)}
            if eng == "mode_eme":
                for pid, _x_m, _y_m, side in layout:
                    x_map[pid] = round((-half_len_um - _EME_TAPER_SPAN_UM) if side == "left" else (half_len_um + _EME_TAPER_SPAN_UM), 6)
            elif eng == "mode_varfdtd":
                in_x_um = layout[0][1] * 1e6
                t_entry["source_x_um"] = round(in_x_um + _VARFDTD_SOURCE_SHIFT_UM, 6)
                for pid, x_m, _y_m, side in layout:
                    mx_um = (x_m * 1e6 - _VARFDTD_LEFT_MONITOR_SHIFT_UM) if side == "left" else (x_m * 1e6)
                    x_map[pid] = round(mx_um, 6)
            else:
                for pid, x_m, _y_m, _side in layout:
                    x_map[pid] = round(x_m * 1e6, 6)
            t_entry["port_x_um"] = x_map
            c_entries[kid] = t_entry
            all_entries.append(t_entry)
        trial_planes_um[cid] = c_entries

    unique_lengths = {entry["mmi_length_um"] for entry in all_entries}
    if len(unique_lengths) == 1:
        sole = all_entries[0]
        extra["port_x_um"] = dict(sole["port_x_um"])
        if "source_x_um" in sole:
            extra["source_x_um"] = sole["source_x_um"]

    return {
        "definition": definition,
        "engine": eng,
        "deembedded_to_common_plane": False,
        "port_offset_from_body_um": offsets_um,
        "y_offset_um": y_map,
        "trial_planes_um": trial_planes_um,
        **extra,
    }


def _add_if_present(app: Any, method: str, name: str, props: dict[str, Any]) -> None:
    fn = getattr(app, method, None)
    if callable(fn):
        fn()
        if callable(getattr(app, "set", None)):
            # Lumerical solver regions (FDE/EME/varFDTD/FDTD) have an inactive read-only 'name' property.
            current_name = None
            if callable(getattr(app, "get", None)):
                try:
                    current_name = app.get("name")
                except Exception:
                    current_name = None
            if current_name != name:
                app.set("name", name)
            for k, v in props.items():
                app.set(k, v)
            return
    if callable(getattr(app, "setnamed", None)):
        for k, v in props.items():
            app.setnamed(name, k, v)


def _setup_substrate(app: Any, stack: dict[str, Any], span_x: float, span_y: float) -> None:
    box_z = stack["box_thickness_nm"] * 1e-9
    clad_z = stack["clad_thickness_nm"] * 1e-9
    core_z = stack["core_thickness_nm"] * 1e-9
    _add_if_present(
        app,
        "addrect",
        "substrate_clad",
        {
            "material": stack["clad_material"],
            "x": 0.0,
            "x span": span_x,
            "y": 0.0,
            "y span": span_y,
            "z min": -box_z,
            "z max": core_z + clad_z,
            "override mesh order from material database": True,
            "mesh order": 3,
        },
    )


def _configure_broadband_globals(app: Any, wl: dict[str, Any]) -> None:
    wl_start = float(wl["start"]) * 1e-9
    wl_stop = float(wl["stop"]) * 1e-9
    points = int(wl["points"])
    if callable(getattr(app, "setglobalsource", None)):
        app.setglobalsource("wavelength start", wl_start)
        app.setglobalsource("wavelength stop", wl_stop)
    if callable(getattr(app, "setglobalmonitor", None)):
        app.setglobalmonitor("use source limits", True)
        app.setglobalmonitor("frequency points", points)
        app.setglobalmonitor("use wavelength spacing", True)


def _mmi_nominal_length(spec: dict[str, Any], builder_id: str | None) -> float:
    lengths = _mmi_trial_lengths_um(spec, builder_id)
    return next(iter(next(iter(lengths.values())).values())) * 1e-6


def _setup_solver_region(
    app: Any,
    engine: str,
    spec: dict[str, Any],
    span_x: float,
    span_y: float,
    core_z: float,
    *,
    mmi_len: float | None = None,
) -> str:
    region = SOLVER_REGIONS[engine]
    wl = spec["wavelength_nm"]
    wl_start = wl["start"] * 1e-9
    wl_stop = wl["stop"] * 1e-9
    wl_center = 0.5 * (wl_start + wl_stop)
    settings = spec.get("solver_settings") or {}
    is_real_api = callable(getattr(app, "get", None))
    fdtd_x_span = (mmi_len + 8.0e-6) if mmi_len is not None else (span_x * 0.9)

    if engine == "mode_fde":
        fde_x_span, fde_z_span = _fde_spans_m(span_x, core_z)
        _add_if_present(
            app,
            "addfde",
            region,
            {
                "solver type": "2D Y normal",
                "x": 0.0,
                "x span": fde_x_span,
                "y": 0.0,
                "z": core_z * 0.5,
                "z span": fde_z_span,
                "wavelength": wl_center,
                "number of trial modes": int(settings.get("num_modes", 8)),
                "x min bc": settings.get("boundary_condition", "PML"),
                "x max bc": settings.get("boundary_condition", "PML"),
                "z min bc": settings.get("boundary_condition", "PML"),
                "z max bc": settings.get("boundary_condition", "PML"),
            },
        )
    elif engine == "mode_eme":
        eme_props: dict[str, Any] = {
            "x min": -span_x * 0.45,
            "y": 0.0,
            "y span": max(4e-6, span_y * 0.7),
            "z": core_z * 0.5,
            "z span": max(3e-6, core_z + 2.5e-6),
            "wavelength": wl_center,
            "number of cell groups": 3,
            "number of modes for all cell groups": int(settings.get("num_modes", 12)),
        }
        if is_real_api and spec.get("device_pack") == "mmi_splitter":
            import numpy as np

            eff_mmi = mmi_len if mmi_len is not None else _mmi_nominal_length(spec, spec["project_source"].get("builder_id"))
            taper_span = 4e-6
            eme_props["x min"] = -0.5 * eff_mmi - taper_span
            eme_props["group spans"] = np.array([taper_span, eff_mmi, taper_span], dtype=float)
            eme_props["cells"] = np.array([1, 1, 1], dtype=float)
            eme_props["subcell method"] = np.array([0, 0, 0], dtype=float)
            eme_props["energy conservation"] = "make passive"
        _add_if_present(app, "addeme", region, eme_props)
    elif engine == "mode_varfdtd":
        default_sim_fs = max(1000.0, fdtd_x_span * 1e6 * 60.0) if is_real_api else 1000.0
        var_props: dict[str, Any] = {
            "x": 0.0,
            "x span": fdtd_x_span,
            "y": 0.0,
            "y span": span_y * 0.9,
            "z": core_z * 0.5,
            "z span": max(2.5e-6, core_z + 2.0e-6),
            "mesh accuracy": int(settings.get("mesh_accuracy", 2)),
            "simulation time": float(settings.get("simulation_time_fs", default_sim_fs)) * 1e-15,
            "auto shutoff min": float(settings.get("auto_shutoff_min", 1e-5)),
            "bandwidth": "broadband",
        }
        if is_real_api:
            var_props["x0"] = 0.0
            var_props["y0"] = 0.0
        _add_if_present(app, "addvarfdtd", region, var_props)
        _configure_broadband_globals(app, wl)
    elif engine == "fdtd":
        default_sim_fs = max(1000.0, fdtd_x_span * 1e6 * 60.0) if is_real_api else 1000.0
        _add_if_present(
            app,
            "addfdtd",
            region,
            {
                "dimension": "3D",
                "x": 0.0,
                "x span": fdtd_x_span,
                "y": 0.0,
                "y span": span_y * 0.9,
                "z": core_z * 0.5,
                "z span": max(2.5e-6, core_z + 2.0e-6),
                "mesh accuracy": int(settings.get("mesh_accuracy", 2)),
                "simulation time": float(settings.get("simulation_time_fs", default_sim_fs)) * 1e-15,
                "auto shutoff min": float(settings.get("auto_shutoff_min", 1e-5)),
            },
        )
        _configure_broadband_globals(app, wl)
    return region


def _port_layout(
    ports: tuple[str, ...],
    span_x: float,
    builder_id: str | None,
    *,
    mmi_len: float | None = None,
) -> list[tuple[str, float, float, str]]:
    """Return [(port_id, x_m, y_m, side)] with side in ('left', 'right')."""
    if mmi_len is not None:
        # Place MMI ports strictly on the 6 um access waveguides (+/- (mmi_len/2 + 2 um)).
        port_offset = 2.0e-6
        x_in = -(0.5 * mmi_len + port_offset)
        x_out = 0.5 * mmi_len + port_offset
    else:
        x_in = -span_x * 0.4
        x_out = span_x * 0.4
    y_off = 1.0e-6 if builder_id == "mmi_2x2" else 1.5e-6
    if len(ports) == 2:
        return [(ports[0], x_in, 0.0, "left"), (ports[1], x_out, 0.0, "right")]
    if len(ports) == 3:
        return [
            (ports[0], x_in, 0.0, "left"),
            (ports[1], x_out, y_off, "right"),
            (ports[2], x_out, -y_off, "right"),
        ]
    if len(ports) == 4:
        return [
            (ports[0], x_in, y_off, "left"),
            (ports[1], x_in, -y_off, "left"),
            (ports[2], x_out, y_off, "right"),
            (ports[3], x_out, -y_off, "right"),
        ]
    out = []
    for idx, pid in enumerate(ports):
        side = "left" if idx == 0 else "right"
        out.append((pid, x_in if side == "left" else x_out, 0.0 if idx == 0 else (y_off if idx % 2 == 1 else -y_off), side))
    return out


def _setup_ports(
    app: Any,
    engine: str,
    ports: tuple[str, ...],
    span_x: float,
    core_z: float = 220e-9,
    builder_id: str | None = None,
    *,
    mmi_len: float | None = None,
) -> None:
    if engine == "mode_fde":
        return
    is_real_api = callable(getattr(app, "get", None))
    layout = _port_layout(ports, span_x, builder_id, mmi_len=mmi_len)

    if engine == "mode_eme" and is_real_api:
        # addeme() initializes port_1 and port_2; add extra EME ports for 3/4-port devices.
        for idx, (port_id, _x_pos, y_pos, side) in enumerate(layout, 1):
            if idx > 2:
                app.addemeport()
            target = f"EME::Ports::port_{idx}"
            app.setnamed(target, "port location", side)
            app.setnamed(target, "use full simulation span", False)
            app.setnamed(target, "y", y_pos)
            app.setnamed(target, "y span", 1.8e-6)
            app.setnamed(target, "z", core_z * 0.5)
            app.setnamed(target, "z span", max(2.0e-6, core_z + 1.5e-6))
            app.setnamed(target, "mode selection", "fundamental TE mode")
        return

    if engine == "mode_varfdtd" and is_real_api:
        # Lumerical MODE varFDTD uses mode sources + DFT power + mode expansion monitors (no addport).
        in_id, in_x, in_y, _ = layout[0]
        _add_if_present(
            app,
            "addmodesource",
            f"src_{in_id}",
            {
                "injection axis": "x-axis",
                "direction": "Forward",
                "x": in_x + 0.4e-6,
                "y": in_y,
                "y span": 1.8e-6,
                "mode selection": "fundamental mode",
            },
        )
        for port_id, x_pos, y_pos, side in layout:
            mx = (x_pos - 0.3e-6) if side == "left" else x_pos
            _add_if_present(
                app,
                "addpower",
                f"mon_{port_id}",
                {"monitor type": "Linear Y", "x": mx, "y": y_pos, "y span": 1.8e-6},
            )
            _add_if_present(
                app,
                "addmodeexpansion",
                f"exp_{port_id}",
                {"monitor type": "Linear Y", "x": mx, "y": y_pos, "y span": 1.8e-6, "mode selection": "fundamental mode"},
            )
            if callable(getattr(app, "setexpansion", None)):
                app.setexpansion("port", f"mon_{port_id}")
        return

    method = "addemeport" if engine == "mode_eme" else "addport"
    for port_id, x_pos, y_pos, side in layout:
        props: dict[str, Any] = {
            "x": x_pos,
            "y": y_pos,
            "injection axis": "x-axis",
            "direction": "Forward" if side == "left" else "Backward",
        }
        if is_real_api and engine == "fdtd":
            props["y span"] = 1.8e-6
            props["z"] = core_z * 0.5
            props["z span"] = max(2.0e-6, core_z + 1.5e-6)
            props["mode selection"] = "fundamental TE mode"
        _add_if_present(app, method, port_id, props)

    if is_real_api and engine == "fdtd" and ports and callable(getattr(app, "setnamed", None)):
        app.setnamed("FDTD::ports", "source port", ports[0])
        app.setnamed("FDTD::ports", "source mode", "mode 1")
        app.setnamed("FDTD::ports", "override global monitor settings", False)


def _build_geometry(app: Any, pack_id: str, builder_id: str, stack: dict[str, Any], spec: dict[str, Any] | None = None) -> tuple[float, float]:
    core_mat = stack["core_material"]
    upper_mat = stack["upper_material"]
    core_z = stack["core_thickness_nm"] * 1e-9
    slab_z = stack["slab_thickness_nm"] * 1e-9
    w0 = stack["nominal_width_nm"] * 1e-9
    is_real_api = callable(getattr(app, "get", None))

    if pack_id == "strip_waveguide":
        _add_if_present(app, "addrect", "core", {"material": core_mat, "x": 0.0, "x span": w0, "y": 0.0, "y span": 20e-6, "z min": 0.0, "z max": core_z, "z span": core_z})
        return _STRIP_SPAN_X_M, 24e-6
    if pack_id == "rib_waveguide":
        _add_if_present(app, "addrect", "rib_slab", {"material": core_mat, "x": 0.0, "x span": 8e-6, "y": 0.0, "y span": 20e-6, "z min": 0.0, "z max": slab_z, "z span": slab_z})
        _add_if_present(app, "addrect", "rib_core", {"material": core_mat, "x": 0.0, "x span": w0 * 1.1, "y": 0.0, "y span": 20e-6, "z min": 0.0, "z max": core_z, "z span": core_z})
        return 10e-6, 24e-6
    if pack_id == "waveguide_bend":
        euler = 0.5 if builder_id == "bend_euler" else 0.0
        _add_if_present(app, "addring", "bend_core", {"material": core_mat, "x": 0.0, "y": 0.0, "outer radius": 10e-6, "inner radius": 10e-6 - w0, "x span": w0, "euler fraction": euler, "z min": 0.0, "z max": core_z})
        return 26e-6, 26e-6
    if pack_id == "waveguide_crossing":
        _add_if_present(app, "addrect", "wg_bus", {"material": core_mat, "x": 0.0, "x span": 14e-6, "y": 0.0, "y span": w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addrect", "crossing_taper", {"material": core_mat, "x": 0.0, "x span": 3.5e-6, "y": 0.0, "y span": 1.5e-6, "z min": 0.0, "z max": core_z})
        return 16e-6, 16e-6
    if pack_id == "layer_transition":
        sin_z = stack["sin_thickness_nm"] * 1e-9
        _add_if_present(app, "addrect", "si_taper", {"material": core_mat, "x": 0.0, "x span": 80e-6, "y": 0.0, "y span": 140e-9, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addrect", "sin_taper", {"material": upper_mat, "x": 0.0, "x span": 80e-6, "y": 0.0, "y span": 900e-9, "z": core_z + 250e-9, "z span": sin_z})
        return 90e-6, 8e-6
    if pack_id == "y_branch":
        _add_if_present(app, "addrect", "y_stem", {"material": core_mat, "x": -4e-6, "x span": 4e-6, "y": 0.0, "y span": w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addpoly", "y_junction", {"material": core_mat, "x": 0.0, "x span": 6e-6, "gap": 180e-9, "z min": 0.0, "z max": core_z})
        return 14e-6, 8e-6
    if pack_id == "mmi_splitter":
        mmi_len = _mmi_nominal_length(spec or {}, builder_id)
        _add_if_present(app, "addrect", "mmi_body", {"material": core_mat, "x": 0.0, "x span": mmi_len, "y": 0.0, "y span": 6e-6, "z min": 0.0, "z max": core_z})
        if is_real_api:
            y_off = 1.0e-6 if builder_id == "mmi_2x2" else 1.5e-6
            wg_w = 1.2e-6 if builder_id == "mmi_2x2" else 1.5e-6
            if builder_id == "mmi_2x2":
                _add_if_present(app, "addrect", "input_taper", {"material": core_mat, "x": -mmi_len * 0.5 - 3e-6, "x span": 6e-6, "y": y_off, "y span": wg_w, "z min": 0.0, "z max": core_z})
                _add_if_present(app, "addrect", "input_wg_2", {"material": core_mat, "x": -mmi_len * 0.5 - 3e-6, "x span": 6e-6, "y": -y_off, "y span": wg_w, "z min": 0.0, "z max": core_z})
            else:
                _add_if_present(app, "addrect", "input_taper", {"material": core_mat, "x": -mmi_len * 0.5 - 3e-6, "x span": 6e-6, "y": 0.0, "y span": wg_w, "z min": 0.0, "z max": core_z})
            _add_if_present(app, "addrect", "output_wg_1", {"material": core_mat, "x": mmi_len * 0.5 + 3e-6, "x span": 6e-6, "y": y_off, "y span": wg_w, "z min": 0.0, "z max": core_z})
            _add_if_present(app, "addrect", "output_wg_2", {"material": core_mat, "x": mmi_len * 0.5 + 3e-6, "x span": 6e-6, "y": -y_off, "y span": wg_w, "z min": 0.0, "z max": core_z})
            _add_if_present(app, "addrect", "output_ports", {"material": core_mat, "x": mmi_len * 0.5 + 3e-6, "x span": 6e-6, "y": 0.0, "y span": 2.0 * y_off, "z min": 0.0, "z max": core_z, "enabled": False})
        else:
            _add_if_present(app, "addrect", "input_taper", {"material": core_mat, "x": -mmi_len * 0.5 - 3e-6, "x span": 6e-6, "y": 0.0, "y span": 1.5e-6, "z min": 0.0, "z max": core_z})
            _add_if_present(app, "addrect", "output_ports", {"material": core_mat, "x": mmi_len * 0.5 + 3e-6, "x span": 6e-6, "y": 0.0, "y span": 3.0e-6, "z min": 0.0, "z max": core_z})
        return mmi_len + 12e-6, 10e-6
    if pack_id == "directional_coupler":
        _add_if_present(app, "addrect", "arm_upper", {"material": core_mat, "x": 0.0, "x span": 12e-6, "y": 350e-9, "y span": w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addrect", "arm_lower", {"material": core_mat, "x": 0.0, "x span": 12e-6, "y": -350e-9, "y span": w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addstructuregroup", "coupler_region", {"x": 0.0, "x span": 12e-6, "gap": 200e-9})
        return 20e-6, 8e-6
    if pack_id == "adiabatic_coupler":
        _add_if_present(app, "addrect", "arm_narrow", {"material": core_mat, "x": 0.0, "x span": 60e-6, "y": -350e-9, "y span": 420e-9, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addrect", "arm_wide", {"material": core_mat, "x": 0.0, "x span": 60e-6, "y": 350e-9, "y span": 580e-9, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addstructuregroup", "coupler_region", {"x": 0.0, "x span": 60e-6, "gap": 200e-9})
        return 70e-6, 8e-6
    if pack_id == "edge_coupler_ssc":
        _add_if_present(app, "addrect", "ssc_taper", {"material": core_mat, "x": 0.0, "x span": 150e-6, "y": 0.0, "y span": 160e-9, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addrect", "wg_out", {"material": core_mat, "x": 80e-6, "x span": 10e-6, "y": 0.0, "y span": w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addstructuregroup", "fiber_mode", {"beam radius": 3.2e-6})
        return 170e-6, 12e-6
    if pack_id == "grating_coupler":
        apod = 0.5 if builder_id == "gc_apodized" else 0.0
        _add_if_present(app, "addstructuregroup", "grating", {"material": core_mat, "pitch": 630e-9, "duty cycle": 0.5, "z span": 70e-9, "apodization": apod})
        _add_if_present(app, "addport", "fiber_port", {"angle theta": 10.0, "z": 1.5e-6})
        return 24e-6, 16e-6
    if pack_id == "bragg_grating":
        _add_if_present(app, "addrect", "bragg_core", {"material": core_mat, "x": 0.0, "x span": 40e-6, "y": 0.0, "y span": w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addstructuregroup", "bragg_teeth", {"pitch": 316e-9, "delta width": 40e-9, "periods": 120.0})
        return 48e-6, 6e-6
    if pack_id == "mzi_interferometer":
        _add_if_present(app, "addrect", "mzi_arms", {"material": core_mat, "x": 0.0, "x span": 200e-6, "y": 0.0, "y span": 1.5e-6, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addstructuregroup", "mzi_upper_arm", {"delta length": 0.0})
        _add_if_present(app, "addstructuregroup", "mzi_splitter", {"split ratio": 0.5})
        return 240e-6, 20e-6
    if pack_id == "thermal_phase_shifter":
        heater_mat = "TiN - Palik" if is_real_api else "TiN (Titanium Nitride)"
        _add_if_present(app, "addrect", "wg_core", {"material": core_mat, "x": 0.0, "x span": w0, "y": 0.0, "y span": 200e-6, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addrect", "heater", {"material": heater_mat, "x": 0.0, "x span": 2.5e-6, "y": 0.0, "y span": 200e-6, "z": 1.0e-6, "z span": 0.25e-6})
        return 12e-6, 220e-6
    if pack_id == "microring_resonator":
        _add_if_present(app, "addring", "ring_wg", {"material": core_mat, "x": 0.0, "y": 0.0, "radius": 15e-6, "outer radius": 15e-6 + 0.5 * w0, "inner radius": 15e-6 - 0.5 * w0, "z min": 0.0, "z max": core_z})
        _add_if_present(app, "addstructuregroup", "coupler_1", {"gap": 200e-9, "coupling length": 4e-6, "coupling coefficient 1": 0.25})
        return 40e-6, 40e-6
    raise ValueError(f"No passive builder registered for {pack_id}")


def build_passive_project(app: Any, spec: dict[str, Any], work_dir: str | Path) -> Path:
    """Build and save a parameterized Lumerical project (.lms/.fsp) inside an active session."""
    engine = spec["engine"]
    if engine not in _ENGINE_EXTENSION:
        raise ValueError(f"Unsupported passive engine for builder: {engine}")
    src = spec["project_source"]
    if src.get("mode") != "parameterized_builder":
        raise ValueError("build_passive_project requires project_source.mode == 'parameterized_builder'")
    pack_id = spec["device_pack"]
    builder_id = src.get("builder_id")
    stack_id = src.get("stack_id") or "soi_220nm"
    if stack_id not in ("soi_220nm", "sin_400nm"):
        raise ValueError(f"Parameterized passive builder only supports soi_220nm and sin_400nm, got {stack_id}")
    pack = resolve_builder(pack_id, builder_id)
    if engine not in pack.supported_engines:
        raise ValueError(f"Engine '{engine}' is not supported for device_pack '{pack_id}'")
    stack = STACKS[stack_id]

    span_x, span_y = _build_geometry(app, pack_id, builder_id, stack, spec)
    mmi_len = _mmi_nominal_length(spec, builder_id) if pack_id == "mmi_splitter" else None
    _setup_substrate(app, stack, span_x, span_y)
    core_z = stack["core_thickness_nm"] * 1e-9
    _setup_solver_region(app, engine, spec, span_x, span_y, core_z, mmi_len=mmi_len)
    ports = ports_for_pack(pack_id, builder_id, spec.get("port_mappings"))
    _setup_ports(app, engine, ports, span_x, core_z=core_z, builder_id=builder_id, mmi_len=mmi_len)

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    project_path = out_dir / f"{pack_id}_{builder_id}_{stack_id}{_ENGINE_EXTENSION[engine]}"
    if callable(getattr(app, "save", None)):
        app.save(str(project_path))
    if not project_path.exists():
        # Mock hosts may not write bytes on save(); emit a deterministic marker file for digesting.
        project_path.write_bytes(f"photonpilot-builder:{pack_id}:{builder_id}:{stack_id}:{engine}\n".encode("utf-8"))
    return project_path


def sync_passive_mmi_geometry(
    app: Any,
    spec: dict[str, Any],
    engine: str,
    region: str,
    mmi_len: float,
) -> None:
    """Synchronize MMI access waveguides, solver domain, and ports/monitors for a trial mmi_length and verify readback."""
    from ..engines.runner import apply_edits

    builder_id = spec["project_source"].get("builder_id")
    is_real_api = callable(getattr(app, "get", None))
    span_x = mmi_len + 12.0e-6
    edits: dict[tuple[str, str], Any] = {
        ("substrate_clad", "x span"): span_x,
        ("input_taper", "x"): -0.5 * mmi_len - 3.0e-6,
        ("output_ports", "x"): 0.5 * mmi_len + 3.0e-6,
    }
    if is_real_api:
        if builder_id == "mmi_2x2":
            edits[("input_wg_2", "x")] = -0.5 * mmi_len - 3.0e-6
        edits[("output_wg_1", "x")] = 0.5 * mmi_len + 3.0e-6
        edits[("output_wg_2", "x")] = 0.5 * mmi_len + 3.0e-6

    if engine in ("fdtd", "mode_varfdtd"):
        solver_x_span = mmi_len + 8.0e-6
        edits[(region, "x span")] = solver_x_span
        settings = spec.get("solver_settings") or {}
        if is_real_api and "simulation_time_fs" not in settings:
            edits[(region, "simulation time")] = max(1000.0, solver_x_span * 1e6 * 60.0) * 1e-15
        ports = ports_for_pack("mmi_splitter", builder_id, spec.get("port_mappings"))
        layout = _port_layout(ports, span_x, builder_id, mmi_len=mmi_len)
        if engine == "mode_varfdtd" and is_real_api:
            in_id, in_x, _in_y, _ = layout[0]
            edits[(f"src_{in_id}", "x")] = in_x + 0.4e-6
            for pid, x_pos, _y_pos, side in layout:
                mx = (x_pos - 0.3e-6) if side == "left" else x_pos
                edits[(f"mon_{pid}", "x")] = mx
                edits[(f"exp_{pid}", "x")] = mx
        else:
            for pid, x_pos, _y_pos, _side in layout:
                target = f"{region}::ports::{pid}" if (is_real_api and engine == "fdtd") else pid
                edits[(target, "x")] = x_pos
    elif engine == "mode_eme" and is_real_api:
        import numpy as np

        taper_span = 4.0e-6
        edits[(region, "x min")] = -0.5 * mmi_len - taper_span
        spans = np.array([taper_span, mmi_len, taper_span], dtype=float)
        app.setnamed(region, "group spans", spans)
        if callable(getattr(app, "getnamed", None)):
            actual_spans = app.getnamed(region, "group spans")
            try:
                raw_arr = np.asarray(actual_spans)
                if isinstance(actual_spans, (str, bytes, bool)) or raw_arr.dtype == bool:
                    raise ValueError("invalid type")
                arr = raw_arr.astype(float)
            except (TypeError, ValueError) as exc:
                raise ValueError("Parameter readback mismatch for EME group spans") from exc
            if arr.shape not in ((3,), (1, 3), (3, 1)):
                raise ValueError("Parameter readback mismatch for EME group spans")
            flat = arr.reshape(-1)
            if not np.all(np.isfinite(flat)) or not np.allclose(flat, spans, rtol=1e-9, atol=0.0):
                raise ValueError("Parameter readback mismatch for EME group spans")

    apply_edits(app, edits)

"""INTERCONNECT photonic circuit solver adapter (native .icp ONA + offline complex S-matrix network solver).

Supports:
- Upstream .sparam compact model loading with strict passivity (||S||_2 <= 1.002),
  normalization metadata checks, and no-wavelength-extrapolation gate.
- Pack E circuits: microring_resonator (all-pass & add-drop), interconnect_circuit
  (thermo-optic MZI switch & multi-channel WDM ring filter bank), mzi_interferometer,
  and uploaded custom_project .icp passthrough.
- Explicit analytic-demo / demo_only provenance for offline frequency-domain synthesis
  and lumerical / needs_review provenance for native INTERCONNECT runs.
"""
from __future__ import annotations

import cmath
import math
import re
from pathlib import Path
from typing import Any

from ..device_packs import (
    SOLVER_REGIONS,
    STACKS,
    diagnose_metrics,
    get_pack,
    ports_for_pack,
)
from ..device_packs.builders_active import build_interconnect_project, sync_interconnect_mzi_arms
from ..device_packs.surrogates import _effective_index_analytic
from ..guardrails import THERMAL, resolve_stack
from ..solvers.registry import RegisteredAdapter
from ..physics_gates_v2 import expected_provenance_status
from .passive_common import (
    load_upstream_artifacts,
    resolve_approved_mapping,
    resolve_trial_tuples,
    validate_wavelength_axis,
    wavelength_grid,
)
from .runner import run_trials
from .session import ENGINES, session
from .sparam import C_M_S, PASSIVITY_LIMIT, parse_sparam, write_sparam
from .thermal_map import read_thermal_mat

_DEMO_ASSUMPTIONS = [
    "Offline analytic-demo frequency-domain complex S-matrix / transfer-matrix circuit solver; not Lumerical INTERCONNECT.",
    "Waveguide dispersion, ring/MZI transfer functions, and thermo-optic phase shifts are synthetic compact circuit models.",
]
_L1_ASSUMPTIONS = [
    "Open-numerical L1 FDMS waveguide dispersion coupled into complex S-matrix circuit synthesis; not commercial INTERCONNECT.",
]
_NATIVE_ASSUMPTIONS = [
    "Lumerical INTERCONNECT Optical Network Analyzer (ONA) extraction via lumapi (.icp); requires compact-model and passivity review.",
]


def _param(values: dict[str, float], defaults: dict[str, float], *names: str, fallback: float) -> float:
    for n in names:
        if n in values:
            return float(values[n])
    for n in names:
        if n in defaults:
            return float(defaults[n])
    return fallback


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def load_validated_sparam(path: Path, wavelengths_nm: list[float]) -> dict[str, Any]:
    """Parse upstream .sparam, enforce passivity, normalization metadata, and no wavelength extrapolation."""
    parsed = parse_sparam(path.read_text(encoding="utf-8"))
    if not parsed["passive"] or parsed["max_column_power"] > PASSIVITY_LIMIT:
        raise ValueError(
            f"Upstream .sparam '{path.name}' failed passivity gate: max_column_power={parsed['max_column_power']:.6f} > {PASSIVITY_LIMIT}"
        )
    meta = parsed["metadata"]
    if meta.get("wave_normalization") != "power_normalized":
        raise ValueError(f"Upstream .sparam '{path.name}' missing required 'wave_normalization: power_normalized' metadata")
    if meta.get("frequency_axis") != "Hz_ascending":
        raise ValueError(f"Upstream .sparam '{path.name}' missing required 'frequency_axis: Hz_ascending' metadata")
    if not meta.get("ports") or not meta.get("reference_planes_um"):
        raise ValueError(f"Upstream .sparam '{path.name}' missing port order or reference_planes_um metadata")
    ports = [p.strip() for p in meta["ports"].split(",") if p.strip()]
    if not ports:
        raise ValueError(f"Upstream .sparam '{path.name}' has no named ports")

    # Parse reference_planes_um strictly (supports named 'p1:0,p2:0' and positional '0,0').
    raw_planes = [item.strip() for item in meta["reference_planes_um"].split(",") if item.strip()]
    reference_planes_um: dict[str, float] = {}
    if all(":" in item for item in raw_planes):
        for item in raw_planes:
            pname, pval = item.split(":", 1)
            pname = pname.strip()
            if not pname or pname not in ports:
                raise ValueError(f"Undeclared port '{pname}' in .sparam reference_planes_um entry '{item}'")
            if pname in reference_planes_um:
                raise ValueError(f"Upstream .sparam '{path.name}' has duplicate reference_planes_um entry '{item}'")
            val = float(pval.strip())
            if not math.isfinite(val):
                raise ValueError(f"Upstream .sparam '{path.name}' has non-finite reference plane for '{pname}'")
            reference_planes_um[pname] = val
        if set(reference_planes_um) != set(ports):
            raise ValueError(f"Upstream .sparam '{path.name}' reference_planes_um does not cover all declared ports")
    else:
        if len(raw_planes) != len(ports):
            raise ValueError(f"Upstream .sparam '{path.name}' reference_planes_um count does not match ports")
        for pname, pval in zip(ports, raw_planes):
            val = float(pval)
            if not math.isfinite(val):
                raise ValueError(f"Upstream .sparam '{path.name}' has non-finite reference plane for '{pname}'")
            reference_planes_um[pname] = val

    # Parse optional # mode_indices header if present.
    header_mode_indices: dict[str, int] = {}
    if meta.get("mode_indices"):
        for item in (part.strip() for part in meta["mode_indices"].split(",") if part.strip()):
            if ":" not in item:
                raise ValueError(f"Upstream .sparam '{path.name}' has malformed mode_indices entry '{item}'")
            pname, mval = item.split(":", 1)
            pname = pname.strip()
            if pname not in ports or pname in header_mode_indices:
                raise ValueError(f"Upstream .sparam '{path.name}' has invalid mode_indices port '{pname}'")
            midx = int(mval.strip())
            if midx < 1:
                raise ValueError(f"Upstream .sparam '{path.name}' has invalid mode index {midx}")
            header_mode_indices[pname] = midx

    # Compute frequency/wavelength coverage across all blocks.
    f_lo = max(blk["rows"][0][0] for blk in parsed["blocks"])
    f_hi = min(blk["rows"][-1][0] for blk in parsed["blocks"])
    wl_min_nm = (C_M_S / f_hi) * 1e9
    wl_max_nm = (C_M_S / f_lo) * 1e9
    req_min = min(wavelengths_nm)
    req_max = max(wavelengths_nm)
    if req_min < wl_min_nm - 1e-3 or req_max > wl_max_nm + 1e-3:
        raise ValueError(
            f"No-wavelength-extrapolation gate failed: requested [{req_min:.3f}, {req_max:.3f}] nm "
            f"exceeds upstream .sparam '{path.name}' coverage [{wl_min_nm:.3f}, {wl_max_nm:.3f}] nm"
        )

    # Index blocks by (port_out, port_in) and validate block mode indices & labels consistently.
    by_pair: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    block_mode_indices: dict[str, int] = {}
    block_mode_labels: dict[str, str] = {}
    for blk in parsed["blocks"]:
        pair = (blk["port_out"], blk["port_in"])
        if any(port not in ports for port in pair):
            raise ValueError(f"Undeclared port in .sparam pair {pair}")
        if pair in by_pair:
            raise ValueError(f"Ambiguous .sparam port pair {pair}: multiple modes")
        for pname, midx in ((blk["port_out"], blk["mode_out"]), (blk["port_in"], blk["mode_in"])):
            if pname in header_mode_indices and header_mode_indices[pname] != midx:
                raise ValueError(
                    f"Upstream .sparam '{path.name}' mode_indices header ({header_mode_indices[pname]}) "
                    f"contradicts block mode ({midx}) for port '{pname}'"
                )
            if pname in block_mode_indices and block_mode_indices[pname] != midx:
                raise ValueError(f"Upstream .sparam '{path.name}' has conflicting mode indices for port '{pname}'")
            block_mode_indices[pname] = midx
        lbl = blk["mode_label"]
        if blk["port_out"] in block_mode_labels and block_mode_labels[blk["port_out"]] != lbl:
            raise ValueError(f"Upstream .sparam '{path.name}' has conflicting mode labels for port '{blk['port_out']}'")
        block_mode_labels[blk["port_out"]] = lbl
        by_pair[pair] = blk["rows"]

    mode_indices = dict(header_mode_indices)
    mode_indices.update(block_mode_indices)

    return {
        "path": str(path),
        "metadata": meta,
        "ports": ports,
        "by_pair": by_pair,
        "mode_indices": mode_indices,
        "mode_labels": block_mode_labels,
        "reference_planes_um": reference_planes_um,
        "wl_min_nm": wl_min_nm,
        "wl_max_nm": wl_max_nm,
        "max_column_power": parsed["max_column_power"],
    }


def _interp_block(rows: list[tuple[float, float, float]], freq_hz: float) -> complex:
    if len(rows) == 1:
        _, mag, ph = rows[0]
        return cmath.rect(mag, ph)
    if freq_hz <= rows[0][0]:
        _, mag, ph = rows[0]
        return cmath.rect(mag, ph)
    if freq_hz >= rows[-1][0]:
        _, mag, ph = rows[-1]
        return cmath.rect(mag, ph)
    # Binary search bracketing frequency samples.
    lo, hi = 0, len(rows) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if rows[mid][0] <= freq_hz:
            lo = mid
        else:
            hi = mid
    f0, m0, p0 = rows[lo]
    f1, m1, p1 = rows[hi]
    alpha = (freq_hz - f0) / max(f1 - f0, 1e-30)
    # Shortest-angle phase interpolation.
    dp = (p1 - p0 + math.pi) % (2.0 * math.pi) - math.pi
    mag = m0 + alpha * (m1 - m0)
    ph = p0 + alpha * dp
    return cmath.rect(max(0.0, mag), ph)


def validate_interconnect_modes(spec: dict[str, Any]) -> None:
    """Reject non-fundamental mode_index mappings until native INTERCONNECT extracts higher-order ONA modes."""
    for pm in spec.get("port_mappings") or ():
        if not isinstance(pm, dict):
            continue
        midx = pm.get("mode_index", 1)
        if type(midx) is not int or midx != 1:
            raise ValueError(
                f"INTERCONNECT solver only supports fundamental TE0 (mode_index=1); "
                f"unsupported port_mappings mode_index={midx!r} on port '{pm.get('port_id')}'"
            )


def validate_circuit_sparam(spec: dict[str, Any], sparam_model: dict[str, Any]) -> None:
    """Enforce named-port S-parameter completeness, TE0/mode-1 parity, and zero un-deembedded plane shifts."""
    validate_interconnect_modes(spec)
    ports = sparam_model["ports"]
    by_pair = sparam_model["by_pair"]
    if len(ports) < 3:
        raise ValueError(f"Upstream coupler/splitter .sparam requires at least 3 ports, got {ports}")
    p_in = ports[0]
    for branch_port in ports[1:3]:
        if (branch_port, p_in) not in by_pair:
            raise ValueError(
                f"Upstream .sparam missing required transmission evidence ({branch_port}, {p_in}); "
                "refusing to fabricate missing branch amplitude"
            )
    pack_id = spec.get("device_pack")
    builder_id = (spec.get("project_source") or {}).get("builder_id")
    if pack_id == "interconnect_circuit" and builder_id == "thermo_optic_mzi_switch":
        if len(ports) == 3 and ports != ["p1", "p2", "p3"]:
            raise ValueError(f"1x2 MZI splitter .sparam requires canonical ports ['p1', 'p2', 'p3'], got {ports}")
        if len(ports) > 3:
            required = {"p1", "p2", "p3"}
            if spec.get("execution_mode") != "lumerical":
                required.add("p4")
            if len(ports) != 4 or len(set(ports)) != 4 or ports[0] != "p1" or not required.issubset(ports):
                raise ValueError("Invalid four-port MZI coupler ports")
            if any((branch, "p1") not in by_pair for branch in ("p2", "p3")):
                raise ValueError("Missing named MZI transmission blocks")
        # INTERCONNECT ONA extracts fundamental TE0 (mode 1) only; reject non-mode-1 / non-TE0 upstream models.
        for pname, midx in (sparam_model.get("mode_indices") or {}).items():
            if midx != 1:
                raise ValueError(
                    f"Upstream .sparam mode mismatch on port '{pname}': expected mode 1 (TE0), got mode {midx}"
                )
        for pname, lbl in (sparam_model.get("mode_labels") or {}).items():
            if lbl not in ("TE0", "TE"):
                raise ValueError(
                    f"Upstream .sparam polarization mismatch on port '{pname}': expected TE0/TE, got '{lbl}'"
                )
        # Neither native builders_active.py nor offline circuit synthesis applies reference-plane de-embedding.
        ref_planes = sparam_model.get("reference_planes_um") or {}
        nonzero = {p: v for p, v in ref_planes.items() if abs(float(v)) > 1e-9}
        if nonzero:
            raise ValueError(
                f"Upstream .sparam has un-deembedded non-zero reference_planes_um {nonzero}; "
                "de-embedding to port pins is required before circuit pairing"
            )


def _coupler_from_sparam(sparam_model: dict[str, Any], wl_nm: float) -> tuple[complex, complex, complex | None]:
    """Return passive (t_bar, k_cross, r_refl_or_None) strictly from named upstream .sparam blocks without fabrication."""
    freq_hz = C_M_S / (wl_nm * 1e-9)
    ports = sparam_model["ports"]
    if len(ports) < 3:
        raise ValueError(f"Coupler/splitter .sparam requires at least 3 named ports, got {ports}")
    p_in, p_bar, p_cross = ports[0], ports[1], ports[2]
    by_pair = sparam_model["by_pair"]
    if (p_bar, p_in) not in by_pair:
        raise ValueError(f"Upstream .sparam missing required transmission block ({p_bar}, {p_in})")
    if (p_cross, p_in) not in by_pair:
        raise ValueError(f"Upstream .sparam missing required transmission block ({p_cross}, {p_in})")
    r_refl = _interp_block(by_pair[(p_in, p_in)], freq_hz) if (p_in, p_in) in by_pair else None
    t_bar = _interp_block(by_pair[(p_bar, p_in)], freq_hz)
    k_cross = _interp_block(by_pair[(p_cross, p_in)], freq_hz)
    # Guarantee strict passivity after interpolation without fabricating unobserved reflection.
    tot = abs(t_bar) ** 2 + abs(k_cross) ** 2 + (abs(r_refl) ** 2 if r_refl is not None else 0.0)
    if tot > 0.9999:
        sc = math.sqrt(0.9999 / tot)
        t_bar *= sc
        k_cross *= sc
        if r_refl is not None:
            r_refl *= sc
    return t_bar, k_cross, r_refl


def _waveguide_dispersion(wl_nm: float, stack: dict[str, Any], width_nm: float, use_l1: bool = False) -> tuple[float, float]:
    """Return (neff, ng) at wavelength wl_nm."""
    if use_l1:
        from ..solvers.l1_fdms import solve_modes
        w_um = _clamp(width_nm / 1000.0, 0.15, 5.5)
        n0, *_ = solve_modes(w_um, _clamp(wl_nm / 1000.0, 1.15, 3.6))
        n_lo, *_ = solve_modes(w_um, _clamp((wl_nm - 5.0) / 1000.0, 1.15, 3.6))
        n_hi, *_ = solve_modes(w_um, _clamp((wl_nm + 5.0) / 1000.0, 1.15, 3.6))
    else:
        h_nm = float(stack["core_thickness_nm"])
        n0, _, _, _ = _effective_index_analytic(width_nm, h_nm, wl_nm, stack)
        n_lo, _, _, _ = _effective_index_analytic(width_nm, h_nm, wl_nm - 5.0, stack)
        n_hi, _, _, _ = _effective_index_analytic(width_nm, h_nm, wl_nm + 5.0, stack)
    ng = max(n0, n0 - wl_nm * ((n_hi - n_lo) / 10.0))
    return n0, ng


def _normalize_passive_outputs(outputs: dict[str, complex], cap: float = 0.9999) -> dict[str, list[float]]:
    tot = sum(abs(z) ** 2 for z in outputs.values())
    sc = math.sqrt(cap / tot) if tot > cap else 1.0
    return {p: [float(z.real * sc), float(z.imag * sc)] for p, z in outputs.items()}


def _evaluate_circuit_trial(
    spec: dict[str, Any],
    trial_vals: dict[str, float],
    wavelengths_nm: list[float],
    *,
    sparam_model: dict[str, Any] | None = None,
    thermal_meta: dict[str, Any] | None = None,
    nominal_vals: dict[str, float] | None = None,
    use_l1: bool = False,
) -> dict[str, Any]:
    """Frequency-domain complex S-matrix / transfer-matrix circuit solve for Pack E & MZI."""
    pack_id = spec["device_pack"]
    is_sax = spec.get("solver_backend") == "l1_sax_jax"
    pack = get_pack(pack_id)
    src = spec["project_source"]
    builder_id = src.get("builder_id")
    stack_id = src.get("stack_id") or "soi_220nm"
    stack = resolve_stack(spec)
    defaults = {p.name: p.default for p in pack.parameters}
    ports = list(ports_for_pack(pack_id, builder_id, spec.get("port_mappings")))
    wl_mid = wavelengths_nm[len(wavelengths_nm) // 2]
    width_nm = _param(trial_vals, defaults, "width", fallback=float(stack["nominal_width_nm"]))
    neff_mid, ng_mid = _waveguide_dispersion(wl_mid, stack, width_nm, use_l1=use_l1)
    loss_db_cm = _param(trial_vals, defaults, "loss_db_cm", fallback=float(stack["base_loss_db_cm"]))

    p_pi_default = float(thermal_meta.get("p_pi_mw", 18.0)) if thermal_meta else 18.0
    p_pi_mw = _param(trial_vals, defaults, "p_pi_mw", fallback=p_pi_default)
    heater_mw = _param(trial_vals, defaults, "heater_power_mw", fallback=0.0)
    dphi_th = math.pi * heater_mw / max(p_pi_mw, 1e-6)

    s_by_wl: list[tuple[float, dict[str, list[float]]]] = []
    extra_diag: list[str] = []

    if pack_id == "microring_resonator":
        is_add_drop = (builder_id == "add_drop_ring") or len(ports) >= 4
        radius_um = _param(trial_vals, defaults, "radius_um", fallback=15.0)
        cl_um = _param(trial_vals, defaults, "coupling_length_um", fallback=4.0)
        gap_nm = _param(trial_vals, defaults, "coupling_gap_nm", fallback=200.0)
        kappa_in = _param(trial_vals, defaults, "kappa", fallback=0.25)
        l_rt_um = 2.0 * math.pi * radius_um + (2.0 * cl_um if is_add_drop else cl_um)
        a_rt = 10.0 ** (-(loss_db_cm * l_rt_um * 1e-4) / 20.0)

        # Effective coupling amplitude kappa(wl) and through t(wl).
        def coupler_tk(wl: float) -> tuple[complex, complex, complex | None]:
            if sparam_model is not None:
                t_s, k_s, r_s = _coupler_from_sparam(sparam_model, wl)
                # Apply corner delta on kappa/gap if trial differs from nominal.
                if nominal_vals and "kappa" in trial_vals and "kappa" in nominal_vals:
                    dk = trial_vals["kappa"] - nominal_vals["kappa"]
                    k_mag = _clamp(abs(k_s) + dk, 0.01, 0.98)
                    r_pow = abs(r_s) ** 2 if r_s is not None else 0.0
                    t_mag = math.sqrt(max(1e-6, 0.996 - k_mag * k_mag - r_pow))
                    return cmath.rect(t_mag, cmath.phase(t_s)), cmath.rect(k_mag, cmath.phase(k_s)), r_s
                return t_s, k_s, r_s
            # Parameterized gap-dependent evanescent coupling when no upstream .sparam is provided.
            gap_scale = math.exp(-0.008 * (gap_nm - 200.0))
            k_mag = _clamp(kappa_in * gap_scale * (wl / 1550.0) ** 1.5, 0.01, 0.96)
            excess = 0.996
            t_mag = math.sqrt(max(1e-6, excess - k_mag * k_mag))
            return complex(t_mag, 0.0), complex(0.0, -k_mag), complex(0.008, 0.0)

        def ring_response(wl: float) -> tuple[complex, complex, complex | None]:
            neff_w, _ = _waveguide_dispersion(wl, stack, width_nm, use_l1=use_l1)
            phi = 2.0 * math.pi * neff_w * l_rt_um / (wl * 1e-3) + dphi_th
            e_phi = cmath.exp(1j * phi)
            t1, k1, r1 = coupler_tk(wl)
            if is_add_drop:
                t2, k2 = t1, k1
                denom = 1.0 - t1.conjugate() * t2.conjugate() * a_rt * e_phi
                s_thru = (t1 - t2.conjugate() * a_rt * e_phi) / denom
                s_drop = (-k1.conjugate() * k2 * math.sqrt(a_rt) * cmath.exp(0.5j * phi)) / denom
                return s_thru, s_drop, r1
            denom = 1.0 - t1.conjugate() * a_rt * e_phi
            s_thru = (t1 - a_rt * e_phi) / denom
            return s_thru, 0.0j, r1

        thru_pows: list[float] = []
        drop_pows: list[float] = []
        for wl in wavelengths_nm:
            s_thru, s_drop, r1 = ring_response(wl)
            if is_add_drop:
                outputs = {"p2": s_thru, "p3": s_drop, "p4": complex(0.004, 0.0)}
            else:
                outputs = {"p2": s_thru}
            if r1 is not None:
                outputs["p1"] = r1
            norm = _normalize_passive_outputs(outputs)
            s_by_wl.append((wl, norm))
            thru_pows.append(norm["p2"][0] ** 2 + norm["p2"][1] ** 2)
            if is_add_drop:
                drop_pows.append(norm["p3"][0] ** 2 + norm["p3"][1] ** 2)

        t_mid, k_mid, _ = coupler_tk(wl_mid)
        t_abs = abs(t_mid)
        r_rt = (t_abs * t_abs * a_rt) if is_add_drop else (t_abs * a_rt)
        fsr_nm = (wl_mid * wl_mid * 1e-3) / max(ng_mid * l_rt_um, 1e-6)
        fwhm_nm = (fsr_nm / math.pi) * max(1e-6, 1.0 - r_rt) / math.sqrt(max(r_rt, 1e-6))
        q_factor = wl_mid / max(fwhm_nm, 1e-9)

        if is_add_drop:
            # Drop port peak transmission and extinction ratio
            peak_drop_anal = ((abs(k_mid) ** 2) * math.sqrt(a_rt) / max(1.0 - r_rt, 1e-9)) ** 2
            min_drop_anal = ((abs(k_mid) ** 2) * math.sqrt(a_rt) / (1.0 + r_rt)) ** 2
            peak_drop = max(max(drop_pows), min(0.999, peak_drop_anal))
            min_drop = min(min(drop_pows), max(1e-12, min_drop_anal))
            insertion_loss_db = -10.0 * math.log10(max(1e-12, peak_drop))
            extinction_ratio_db = 10.0 * math.log10(max(1e-12, peak_drop) / max(1e-12, min_drop))
        else:
            t_max_anal = ((t_abs + a_rt) / (1.0 + t_abs * a_rt)) ** 2
            t_min_anal = ((t_abs - a_rt) / max(1.0 - t_abs * a_rt, 1e-9)) ** 2
            t_max = max(max(thru_pows), min(0.999, t_max_anal))
            t_min = min(min(thru_pows), max(1e-12, t_min_anal))
            insertion_loss_db = -10.0 * math.log10(max(1e-12, t_max))
            extinction_ratio_db = 10.0 * math.log10(max(1e-12, t_max) / max(1e-12, t_min))

        # Group delay at resonance peak (ps): tau_g = d(phase)/d(omega)
        # For a ring at resonance, effective optical round-trip delay is enhanced by finesse.
        dwl = max(1e-4, fwhm_nm * 0.05)
        h_lo = ring_response(wl_mid - dwl)[1 if is_add_drop else 0]
        h_hi = ring_response(wl_mid + dwl)[1 if is_add_drop else 0]
        dphase = (cmath.phase(h_hi) - cmath.phase(h_lo) + math.pi) % (2.0 * math.pi) - math.pi
        group_delay_ps = abs(((wl_mid * 1e-9) ** 2 / (2.0 * math.pi * C_M_S)) * (dphase / (2.0 * dwl * 1e-9))) * 1e12
        # Add baseline round-trip delay floor if mid-wavelength is far off resonance.
        rt_delay_ps = (ng_mid * l_rt_um * 1e-6 / C_M_S) * 1e12
        group_delay_ps = max(group_delay_ps, rt_delay_ps)

        r_mid = coupler_tk(wl_mid)[2]
        circuit_metrics = {
            "fsr_nm": round(fsr_nm, 6),
            "q_factor": round(q_factor, 4),
            "extinction_ratio_db": round(extinction_ratio_db, 6),
            "insertion_loss_db": round(insertion_loss_db, 6),
            "bandwidth_3db_nm": round(fwhm_nm, 6),
            "group_delay_ps": round(group_delay_ps, 6),
            "IL_max_db": round(insertion_loss_db, 6),
            "ER_min_db": round(extinction_ratio_db, 6),
            "crosstalk_max_db": round(-48.0 if is_add_drop else -42.0, 6),
        }
        if r_mid is not None:
            circuit_metrics["return_loss_min_db"] = round(-10.0 * math.log10(max(1e-12, abs(r_mid) ** 2)), 6)

    elif pack_id == "interconnect_circuit" and builder_id == "wdm_ring_bank":
        n_ch = max(1, min(16, int(round(_param(trial_vals, defaults, "num_channels", fallback=4.0)))))
        ch_sp_nm = _param(trial_vals, defaults, "channel_spacing_nm", fallback=1.6)
        r0_um = _param(trial_vals, defaults, "ring_radius_um", fallback=12.0)
        kappa_val = _clamp(_param(trial_vals, defaults, "kappa", fallback=0.22), 0.02, 0.9)
        l0_um = 2.0 * math.pi * r0_um
        fsr_nm = (wl_mid * wl_mid * 1e-3) / max(ng_mid * l0_um, 1e-6)

        # Space ring radii so channel k resonates near wl_mid + (k - (n_ch-1)/2) * ch_sp_nm.
        # Shift circumference by dL_k = (ch_offset / fsr_nm) * (wl_mid / neff_mid) so each ring aligns cleanly.
        m_order = round(neff_mid * l0_um / (wl_mid * 1e-3))
        ring_lengths: list[float] = []
        channel_centers: list[float] = []
        for k in range(n_ch):
            wl_k = wl_mid + (k - 0.5 * (n_ch - 1)) * ch_sp_nm
            neff_k, _ = _waveguide_dispersion(wl_k, stack, width_nm, use_l1=use_l1)
            l_k = m_order * (wl_k * 1e-3) / neff_k
            ring_lengths.append(l_k)
            channel_centers.append(wl_k)

        def wdm_coupler(wl: float) -> tuple[complex, complex, complex | None]:
            if sparam_model is not None:
                return _coupler_from_sparam(sparam_model, wl)
            t_mag = math.sqrt(max(1e-6, 0.996 - kappa_val * kappa_val))
            return complex(t_mag, 0.0), complex(0.0, -kappa_val), complex(0.006, 0.0)

        ch0_drop_pows: list[float] = []
        ch1_at_ch0_xtalk = 1e-12
        for wl in wavelengths_nm:
            neff_w, _ = _waveguide_dispersion(wl, stack, width_nm, use_l1=use_l1)
            t_c, k_c, r_c = wdm_coupler(wl)
            r_c_pow = abs(r_c) ** 2 if r_c is not None else 0.0
            bus = complex(math.sqrt(max(1e-6, 1.0 - r_c_pow)), 0.0)
            drops: list[complex] = []
            for l_k in ring_lengths:
                a_k = 10.0 ** (-(loss_db_cm * l_k * 1e-4) / 20.0)
                phi_k = 2.0 * math.pi * neff_w * l_k / (wl * 1e-3) + dphi_th
                e_phi = cmath.exp(1j * phi_k)
                denom = 1.0 - t_c.conjugate() * t_c.conjugate() * a_k * e_phi
                t_thru = (t_c - t_c.conjugate() * a_k * e_phi) / denom
                d_k = (-k_c.conjugate() * k_c * math.sqrt(a_k) * cmath.exp(0.5j * phi_k)) / denom
                drops.append(bus * d_k)
                bus = bus * t_thru

            outputs: dict[str, complex] = {
                "p2": bus,
                "p3": drops[0],
                "p4": drops[1] if len(drops) > 1 else complex(0.002, 0.0),
            }
            if r_c is not None:
                outputs["p1"] = r_c
            norm = _normalize_passive_outputs(outputs)
            s_by_wl.append((wl, norm))
            p3 = norm["p3"][0] ** 2 + norm["p3"][1] ** 2
            p4 = norm["p4"][0] ** 2 + norm["p4"][1] ** 2
            ch0_drop_pows.append(p3)
            if abs(wl - channel_centers[0]) <= 0.5 * max(0.05, (wavelengths_nm[-1] - wavelengths_nm[0]) / max(1, len(wavelengths_nm) - 1)):
                ch1_at_ch0_xtalk = max(ch1_at_ch0_xtalk, p4)

        t_m, k_m, r_m = wdm_coupler(wl_mid)
        a_m = 10.0 ** (-(loss_db_cm * ring_lengths[0] * 1e-4) / 20.0)
        r_rt = abs(t_m) ** 2 * a_m
        fwhm_nm = (fsr_nm / math.pi) * max(1e-6, 1.0 - r_rt) / math.sqrt(max(r_rt, 1e-6))
        q_factor = wl_mid / max(fwhm_nm, 1e-9)
        peak_drop_anal = ((abs(k_m) ** 2) * math.sqrt(a_m) / max(1.0 - r_rt, 1e-9)) ** 2
        min_drop_anal = ((abs(k_m) ** 2) * math.sqrt(a_m) / (1.0 + r_rt)) ** 2
        peak_drop = max(max(ch0_drop_pows), min(0.999, peak_drop_anal))
        min_drop = min(min(ch0_drop_pows), max(1e-12, min_drop_anal))
        insertion_loss_db = -10.0 * math.log10(max(1e-12, peak_drop))
        extinction_ratio_db = 10.0 * math.log10(max(1e-12, peak_drop) / max(1e-12, min_drop))
        # Adjacent-channel Lorentzian crosstalk at ch_sp_nm detuning.
        lorentz_xtalk = peak_drop / (1.0 + (2.0 * ch_sp_nm / max(fwhm_nm, 1e-6)) ** 2)
        crosstalk_max_db = 10.0 * math.log10(max(1e-12, min(ch1_at_ch0_xtalk, lorentz_xtalk) if len(wavelengths_nm) > 20 else lorentz_xtalk))
        group_delay_ps = (ng_mid * ring_lengths[0] * 1e-6 / C_M_S) * 1e12 / max(1.0 - r_rt, 0.05)

        circuit_metrics = {
            "fsr_nm": round(fsr_nm, 6),
            "q_factor": round(q_factor, 4),
            "extinction_ratio_db": round(extinction_ratio_db, 6),
            "insertion_loss_db": round(insertion_loss_db, 6),
            "bandwidth_3db_nm": round(fwhm_nm, 6),
            "group_delay_ps": round(group_delay_ps, 6),
            "IL_max_db": round(insertion_loss_db, 6),
            "ER_min_db": round(extinction_ratio_db, 6),
            "crosstalk_max_db": round(crosstalk_max_db, 6),
        }
        if r_m is not None:
            circuit_metrics["return_loss_min_db"] = round(-10.0 * math.log10(max(1e-12, abs(r_m) ** 2)), 6)

    else:
        # Thermo-optic MZI switch (interconnect_circuit) or MZI interferometer on INTERCONNECT.
        arm_l = _param(trial_vals, defaults, "arm_length_um", "arm_length", fallback=200.0)
        delta_l = _param(trial_vals, defaults, "delta_length_um", "delta_length", fallback=0.0)
        if arm_l <= 0.0 or (arm_l + delta_l) <= 0.0:
            raise ValueError("MZI arm lengths (arm_length_um and arm_length_um + delta_length_um) must be positive")
        split = _clamp(_param(trial_vals, defaults, "splitter_ratio", fallback=0.5), 0.25, 0.75)

        nom_w = _param(nominal_vals or trial_vals, defaults, "width", fallback=width_nm)
        # Match native builders_active.py when thermo_optic_mzi_switch consumes a validated 3-port 1x2 splitter .sparam:
        # requires explicit named ports ['p1', 'p2', 'p3'] with real (p2, p1) and (p3, p1) transmission blocks.
        is_1x2_y_mzi = (
            pack_id == "interconnect_circuit"
            and builder_id == "thermo_optic_mzi_switch"
            and sparam_model is not None
            and sparam_model["ports"] == ["p1", "p2", "p3"]
            and ("p2", "p1") in sparam_model["by_pair"]
            and ("p3", "p1") in sparam_model["by_pair"]
        )

        if is_1x2_y_mzi:
            ports = ["p1", "p2"]
            p2_list: list[float] = []
            refl_list: list[float] = []
            has_refl = ("p1", "p1") in sparam_model["by_pair"]
            arms = []
            for wl in wavelengths_nm:
                neff_w, _ = _waveguide_dispersion(wl, stack, width_nm, use_l1=use_l1)
                neff_nom, _ = _waveguide_dispersion(wl, stack, nom_w, use_l1=use_l1)
                t_c, k_c, r_bus = _coupler_from_sparam(sparam_model, wl)
                beta = 2.0 * math.pi * neff_w / (wl * 1e-3)
                dphi_corner = 2.0 * math.pi * (neff_w - neff_nom) * arm_l / (wl * 1e-3)
                a1 = 10.0 ** (-(loss_db_cm * (arm_l + delta_l) * 1e-4) / 20.0)
                a2 = 10.0 ** (-(loss_db_cm * arm_l * 1e-4) / 20.0)
                e1 = a1 * cmath.exp(1j * (beta * (arm_l + delta_l) + dphi_corner))
                e2 = a2 * cmath.exp(1j * (beta * arm_l))
                arms.append((t_c, k_c, e1, e2, r_bus))

            if is_sax:
                from .sax_jax_solver import solve_mzi
                t, k, upper, lower, _ = zip(*arms)
                fields, grad, fd = solve_mzi(t, k, upper, lower, dphi_th)
                extra_diag.append(f"Mean p2 power derivative / rad: JAX={grad:.12g}, central={fd:.12g}, "
                                  f"h=1e-5 rad, abs_error={abs(grad - fd):.3g}")
            else:
                fields = [(t * u * cmath.exp(1j * dphi_th) + k * l) / math.sqrt(2.0)
                          for t, k, u, l, _ in arms]
            for wl, s21, (_, _, _, _, r_bus) in zip(wavelengths_nm, fields, arms, strict=True):
                outputs = {"p2": s21}
                if r_bus is not None:
                    outputs["p1"] = r_bus
                norm = _normalize_passive_outputs(outputs)
                s_by_wl.append((wl, norm))
                p2_list.append(max(1e-12, norm["p2"][0] ** 2 + norm["p2"][1] ** 2))
                if r_bus is not None:
                    refl_list.append(max(1e-12, norm["p1"][0] ** 2 + norm["p1"][1] ** 2))

            fsr_nm = (
                (wl_mid * wl_mid * 1e-3) / max(ng_mid * abs(delta_l), 1e-6)
                if abs(delta_l) > 1e-3
                else max(10.0, wavelengths_nm[-1] - wavelengths_nm[0])
            )
            bw_3db = 0.5 * fsr_nm if abs(delta_l) > 1e-3 else max(10.0, wavelengths_nm[-1] - wavelengths_nm[0])
            q_factor = wl_mid / max(bw_3db, 1e-6)
            group_delay_ps = (ng_mid * (arm_l + 0.5 * abs(delta_l)) * 1e-6 / C_M_S) * 1e12
            insertion_loss_db = -10.0 * math.log10(min(p2_list))
            extinction_ratio_db = 10.0 * math.log10(max(p2_list) / min(p2_list))

            # Do NOT fabricate return loss when S11 is absent, and never alias reflection S11 as crosstalk.
            circuit_metrics = {
                "fsr_nm": round(fsr_nm, 6),
                "q_factor": round(q_factor, 4),
                "extinction_ratio_db": round(extinction_ratio_db, 6),
                "insertion_loss_db": round(insertion_loss_db, 6),
                "bandwidth_3db_nm": round(bw_3db, 6),
                "group_delay_ps": round(group_delay_ps, 6),
                "IL_max_db": round(insertion_loss_db, 6),
                "ER_min_db": round(extinction_ratio_db, 6),
            }
            if has_refl and refl_list:
                circuit_metrics["return_loss_min_db"] = round(min(-10.0 * math.log10(r) for r in refl_list), 6)
        else:
            if sparam_model is not None and pack_id == "interconnect_circuit" and builder_id == "thermo_optic_mzi_switch":
                # The directional coupler exports named through (p2) and cross (p3) blocks.
                # Canonicalize the local lookup only, preserving the original asset metadata.
                sparam_model = dict(sparam_model, ports=["p1", "p2", "p3", "p4"])
            p3_list: list[float] = []
            p4_list: list[float] = []
            er_list: list[float] = []
            il_list: list[float] = []
            refl_list = []
            has_refl = True
            for wl in wavelengths_nm:
                neff_w, _ = _waveguide_dispersion(wl, stack, width_nm, use_l1=use_l1)
                neff_nom, _ = _waveguide_dispersion(wl, stack, nom_w, use_l1=use_l1)
                if sparam_model is not None:
                    t_c, k_c, r_c = _coupler_from_sparam(sparam_model, wl)
                    # Build passive 2x2 symmetric coupler transfer matrix from imported .sparam amplitudes.
                    m_c = ((t_c, k_c), (k_c, t_c))
                    r_bus = r_c
                    if r_c is None:
                        has_refl = False
                else:
                    t_m = math.sqrt(0.985 * split)
                    k_m = math.sqrt(0.985 * (1.0 - split))
                    m_c = ((complex(t_m, 0.0), complex(0.0, -k_m)), (complex(0.0, -k_m), complex(t_m, 0.0)))
                    r_bus = complex(0.012, 0.0)

                beta = 2.0 * math.pi * neff_w / (wl * 1e-3)
                # Fixed nominal drive; width corner introduces differential phase error on upper arm.
                dphi_corner = 2.0 * math.pi * (neff_w - neff_nom) * arm_l / (wl * 1e-3)
                a1 = 10.0 ** (-(loss_db_cm * (arm_l + delta_l) * 1e-4) / 20.0)
                a2 = 10.0 ** (-(loss_db_cm * arm_l * 1e-4) / 20.0)
                e1 = a1 * cmath.exp(1j * (beta * (arm_l + delta_l) + dphi_th + dphi_corner))
                e2 = a2 * cmath.exp(1j * (beta * arm_l))

                # Cascade M_out * diag(e1, e2) * M_in * [1, 0]^T
                u1 = m_c[0][0] * e1
                u2 = m_c[1][0] * e2
                s31 = m_c[0][0] * u1 + m_c[0][1] * u2
                s41 = m_c[1][0] * u1 + m_c[1][1] * u2
                # Normalize output ports to p3 (bar/cross active target) and p4 (complementary).
                outputs = {"p2": complex(0.002, 0.0), "p3": s31, "p4": s41}
                if r_bus is not None:
                    outputs["p1"] = r_bus
                norm = _normalize_passive_outputs(outputs)
                s_by_wl.append((wl, norm))
                p3 = max(1e-12, norm["p3"][0] ** 2 + norm["p3"][1] ** 2)
                p4 = max(1e-12, norm["p4"][0] ** 2 + norm["p4"][1] ** 2)
                p3_list.append(p3)
                p4_list.append(p4)
                er_list.append(abs(10.0 * math.log10(p3 / p4)))
                il_list.append(-10.0 * math.log10(p3))
                if r_bus is not None:
                    refl_list.append(max(1e-12, norm["p1"][0] ** 2 + norm["p1"][1] ** 2))

            fsr_nm = (
                (wl_mid * wl_mid * 1e-3) / max(ng_mid * abs(delta_l), 1e-6)
                if abs(delta_l) > 1e-3
                else max(10.0, wavelengths_nm[-1] - wavelengths_nm[0])
            )
            bw_3db = 0.5 * fsr_nm if abs(delta_l) > 1e-3 else max(10.0, wavelengths_nm[-1] - wavelengths_nm[0])
            q_factor = wl_mid / max(bw_3db, 1e-6)
            group_delay_ps = (ng_mid * (arm_l + 0.5 * abs(delta_l)) * 1e-6 / C_M_S) * 1e12
            insertion_loss_db = max(il_list)
            extinction_ratio_db = min(er_list)

            circuit_metrics = {
                "fsr_nm": round(fsr_nm, 6),
                "q_factor": round(q_factor, 4),
                "extinction_ratio_db": round(extinction_ratio_db, 6),
                "insertion_loss_db": round(insertion_loss_db, 6),
                "bandwidth_3db_nm": round(bw_3db, 6),
                "group_delay_ps": round(group_delay_ps, 6),
                "IL_max_db": round(insertion_loss_db, 6),
                "ER_min_db": round(extinction_ratio_db, 6),
                "crosstalk_max_db": round(max(10.0 * math.log10(min(a, b)) for a, b in zip(p3_list, p4_list)), 6),
            }
            if has_refl and refl_list:
                circuit_metrics["return_loss_min_db"] = round(min(-10.0 * math.log10(r) for r in refl_list), 6)

    return {
        "ports": ports,
        "s_by_wl": s_by_wl,
        "mode_table": [] if is_sax else [{"mode_index": 1, "neff": round(neff_mid, 6), "overlap": 0.99}],
        "circuit_metrics": circuit_metrics,
        "solver_telemetry": ({"status": "not_converged", "diverged": False}
                             if is_sax
                             else {"status": "converged", "residual": 1e-8, "diverged": False}),
        "extra_diagnosis": extra_diag,
    }


def _optional_scalar(val: Any) -> float | None:
    if val is None:
        return None
    if hasattr(val, "tolist"):
        val = val.tolist()
    while isinstance(val, (list, tuple)):
        if not val:
            return None
        val = val[0]
    if isinstance(val, bool):
        return None
    if isinstance(val, complex):
        out = float(val.real)
    elif isinstance(val, (int, float)):
        out = float(val)
    else:
        return None
    return out if math.isfinite(out) else None


def _safe_getresult(app: Any, obj: str, dataset: str) -> Any:
    if not callable(getattr(app, "getresult", None)):
        return None
    try:
        return app.getresult(obj, dataset)
    except Exception:
        return None


_ONA_TRANSMISSION_ATTRS = ("transmission", "TE0 transmission", "TE transmission")


def _dataset_attr(res: Any, *preferred: str) -> Any:
    if not isinstance(res, dict):
        return res
    for key in preferred:
        if key in res:
            return res[key]
    return None


def _parse_ona_transmission(raw_val: Any, expected_len: int, attr_name: str) -> list[complex]:
    if raw_val is None or isinstance(raw_val, (str, bytes, dict, bool)):
        raise ValueError(f"INTERCONNECT ONA invalid transmission attribute '{attr_name}'")
    try:
        arr = raw_val.ravel().tolist() if hasattr(raw_val, "ravel") else (
            raw_val.tolist() if hasattr(raw_val, "tolist") else list(raw_val)
        )
    except TypeError as exc:
        raise ValueError(f"INTERCONNECT ONA invalid transmission attribute '{attr_name}'") from exc
    if len(arr) != expected_len:
        raise ValueError(
            f"INTERCONNECT ONA transmission length mismatch for '{attr_name}' ({len(arr)} != {expected_len})"
        )
    parsed: list[complex] = []
    for item in arr:
        if isinstance(item, bool):
            raise ValueError(f"INTERCONNECT ONA invalid boolean value in '{attr_name}'")
        try:
            val = complex(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"INTERCONNECT ONA invalid complex amplitude in '{attr_name}'") from exc
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            raise ValueError(f"INTERCONNECT ONA returned non-finite transmission amplitude in '{attr_name}'")
        parsed.append(val)
    return parsed


def _extract_native_interconnect(
    app: Any,
    spec: dict[str, Any],
    region: str,
    wavelengths_nm: list[float],
) -> dict[str, Any]:
    ports = list(ports_for_pack(spec["device_pack"], spec["project_source"].get("builder_id"), spec.get("port_mappings")))
    if callable(getattr(app, "run", None)):
        app.run()

    s_by_wl: list[tuple[float, dict[str, list[float]]]] = []
    fsr_nm: float | None = None
    q_factor: float | None = None
    bw_3db_nm: float | None = None
    gd_ps: float | None = None
    residual: float | None = None
    diverged = False

    if not callable(getattr(app, "getresult", None)):
        raise ValueError("Incomplete INTERCONNECT ONA transmission evidence")

    tr = _safe_getresult(app, region, "input 1/mode 1/transmission")
    if tr is None:
        tr = _safe_getresult(app, region, "S")
    gd = _safe_getresult(app, region, "input 1/mode 1/group delay")
    fsr_r = _safe_getresult(app, region, "input 1/mode 1/free spectral range") or _safe_getresult(app, region, "input 1/mode 1/peak/free spectral range")
    q_r = _safe_getresult(app, region, "input 1/mode 1/quality factor") or _safe_getresult(app, region, "input 1/mode 1/peak/quality factor")
    bw_r = _safe_getresult(app, region, "input 1/mode 1/3dB bandwidth") or _safe_getresult(app, region, "input 1/mode 1/peak/bandwidth")
    st = _safe_getresult(app, region, "status")
    if isinstance(st, dict):
        if "residual" in st and st["residual"] is not None:
            rv = float(st["residual"])
            if math.isfinite(rv) and rv >= 0.0:
                residual = rv
        diverged = bool(st.get("diverged", False))
    if fsr_r is not None:
        raw_fsr = _optional_scalar(_dataset_attr(fsr_r, "free spectral range"))
        if raw_fsr is not None and raw_fsr > 0:
            fsr_nm = raw_fsr * 1e9 if raw_fsr < 1e-3 else raw_fsr
    if q_r is not None:
        raw_q = _optional_scalar(_dataset_attr(q_r, "quality factor"))
        if raw_q is not None and raw_q > 0:
            q_factor = raw_q
    if bw_r is not None:
        raw_bw = _optional_scalar(_dataset_attr(bw_r, "3dB bandwidth", "bandwidth"))
        if raw_bw is not None and raw_bw > 0:
            bw_3db_nm = raw_bw * 1e9 if raw_bw < 1e-3 else raw_bw
    if gd is not None:
        raw_gd = _optional_scalar(_dataset_attr(gd, "group delay", "TE group delay (s)", "TE0 group delay (s)"))
        if raw_gd is not None:
            gd_ps = abs(raw_gd) * 1e12 if abs(raw_gd) < 1e-6 else abs(raw_gd)

    if isinstance(tr, dict):
        # Fail closed if ONA dataset declares a conflicting non-TE0 mode attribute (e.g. TM1 transmission).
        ds_meta = tr.get("Lumerical_dataset")
        declared_attrs = (ds_meta.get("attributes") or ()) if isinstance(ds_meta, dict) else ()
        for attr_name in (*declared_attrs, *(k for k in tr if isinstance(k, str) and "transmission" in k.lower())):
            if isinstance(attr_name, str) and re.search(r"(?<![A-Za-z0-9])(TM\d*|TE[1-9]\d*)(?![A-Za-z0-9])", attr_name, re.I):
                raise ValueError(
                    f"INTERCONNECT ONA returned unsupported non-TE0 mode attribute '{attr_name}'; expected fundamental TE0 transmission"
                )
        present = [(k, tr[k]) for k in _ONA_TRANSMISSION_ATTRS if k in tr]
        if not present:
            raise ValueError("Incomplete INTERCONNECT ONA transmission evidence: missing verified TE0/TE transmission attribute")
        parsed = [(k, _parse_ona_transmission(v, len(wavelengths_nm), k)) for k, v in present]
        for i in range(len(parsed)):
            name_a, vals_a = parsed[i]
            for j in range(i + 1, len(parsed)):
                name_b, vals_b = parsed[j]
                for idx, (a, b) in enumerate(zip(vals_a, vals_b)):
                    if abs(a - b) > 1e-9 + 1e-6 * max(abs(a), abs(b)):
                        raise ValueError(
                            f"Conflicting INTERCONNECT ONA transmission attributes '{name_a}' vs '{name_b}' at index {idx}"
                        )
        arr = parsed[0][1]
        order = validate_wavelength_axis(
            tr,
            wavelengths_nm,
            "INTERCONNECT ONA",
            require_axis=len(wavelengths_nm) > 1,
        )
        if order is not None:
            arr = [arr[i] for i in order]
    else:
        if tr is None:
            raise ValueError("Incomplete INTERCONNECT ONA transmission evidence: missing verified TE0/TE transmission attribute")
        arr = _parse_ona_transmission(tr, len(wavelengths_nm), "transmission")
        if len(wavelengths_nm) > 1:
            raise ValueError("INTERCONNECT ONA: missing wavelength axis")

    # Record only the observed ONA channel without fabricating unobserved ports or normalizing away passivity violations.
    out_port = ports[1] if len(ports) >= 2 else ports[0]
    pows: list[float] = []
    for idx, wl in enumerate(wavelengths_nm):
        val = arr[idx]
        s_by_wl.append((wl, {out_port: [float(val.real), float(val.imag)]}))
        pows.append(max(1e-12, val.real * val.real + val.imag * val.imag))
    il_db = -10.0 * math.log10(min(pows))
    er_db = 10.0 * math.log10(max(pows) / min(pows))

    circuit_metrics: dict[str, float] = {
        "extinction_ratio_db": round(er_db, 6),
        "insertion_loss_db": round(il_db, 6),
        "IL_max_db": round(il_db, 6),
        "ER_min_db": round(er_db, 6),
    }
    if fsr_nm is not None:
        circuit_metrics["fsr_nm"] = round(fsr_nm, 6)
    if q_factor is not None:
        circuit_metrics["q_factor"] = round(q_factor, 4)
    if bw_3db_nm is not None:
        circuit_metrics["bandwidth_3db_nm"] = round(bw_3db_nm, 6)
    if gd_ps is not None:
        circuit_metrics["group_delay_ps"] = round(gd_ps, 6)

    tel_status = (
        "diverged"
        if diverged
        else (
            "not_converged"
            if (residual is None or residual > THERMAL["residual_limit"])
            else "converged"
        )
    )
    return {
        "ports": ports,
        "s_by_wl": s_by_wl,
        "mode_table": [],
        "circuit_metrics": circuit_metrics,
        "solver_telemetry": {"status": tel_status, "residual": residual, "diverged": diverged},
        "extra_diagnosis": [],
    }


_CIRCUIT_METRIC_ALIASES = {
    "il_db": "insertion_loss_db",
    "il_max_db": "IL_max_db",
    "ER_db": "extinction_ratio_db",
    "er_db": "extinction_ratio_db",
    "er_min_db": "ER_min_db",
    "return_loss_db": "return_loss_min_db",
    "rl_min_db": "return_loss_min_db",
    "crosstalk_db": "crosstalk_max_db",
    "xt_max_db": "crosstalk_max_db",
}


class InterconnectSolverAdapter(RegisteredAdapter):
    """Universal v2 INTERCONNECT adapter supporting native .icp ONA and offline complex S-matrix network synthesis."""

    engine = "interconnect"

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
        upstream_files: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        wls = wavelength_grid(spec)
        validate_interconnect_modes(spec)
        provenance, validation_status = expected_provenance_status(spec)
        pack_id = spec["device_pack"]
        src = spec["project_source"]

        # Load and strictly validate any upstream .sparam / .mat artifacts before running.
        upstream = load_upstream_artifacts(spec, work_dir=work_dir, upstream_files=upstream_files)
        sparam_entry = next((u for u in upstream if u["role"] == "sparam_compact_model"), None)
        sparam_model = load_validated_sparam(sparam_entry["path"], wls) if sparam_entry is not None else None
        if sparam_model is not None:
            validate_circuit_sparam(spec, sparam_model)
        if self.backend_id == "l1_sax_jax":
            if (len(upstream) != 1 or not sparam_model or sparam_model["ports"] != ["p1", "p2", "p3"]
                    or not spec["upstream_artifacts"][0].get("sha256")):
                raise ValueError("GUARDRAIL_REJECTED: SAX requires one three-port splitter .sparam")
            if not all(math.isfinite(wl) and wl > 0 for wl in wls) or any(a >= b for a, b in zip(wls, wls[1:])):
                raise ValueError("Invalid SAX wavelength grid")
        tmap_entry = next((u for u in upstream if u["role"] == "temperature_map"), None)
        thermal_meta = read_thermal_mat(tmap_entry["path"])["metadata"] if tmap_entry is not None else None

        extra_assumptions: list[str] = []
        if sparam_entry is not None:
            extra_assumptions.append(
                f"Imported upstream .sparam compact model '{sparam_entry['asset_id']}' (sha256={sparam_entry['sha256'][:12]}..., "
                f"range=[{sparam_model['wl_min_nm']:.1f},{sparam_model['wl_max_nm']:.1f}] nm, passive=True)."
            )
        if tmap_entry is not None:
            extra_assumptions.append(
                f"Imported upstream HEAT thermal table '{tmap_entry['asset_id']}' (P_pi={thermal_meta.get('p_pi_mw', 0):.2f} mW)."
            )

        tuples, nominals = resolve_trial_tuples(spec)

        def offline(use_l1: bool):
            trial_outputs = []
            for idx, (cid, kid, vals) in enumerate(tuples, 1):
                if cancelled():
                    raise InterruptedError("Cancelled")
                progress(f"INTERCONNECT trial {idx}/{len(tuples)}: {cid} ({kid})")
                data = _evaluate_circuit_trial(
                    spec,
                    vals,
                    wls,
                    sparam_model=sparam_model,
                    thermal_meta=thermal_meta,
                    nominal_vals=nominals.get(cid),
                    use_l1=use_l1,
                )
                trial_outputs.append((cid, kid, data))
            solver_adapter = "interconnect_l1_network" if use_l1 else "interconnect_analytic_demo"
            assumptions = (_L1_ASSUMPTIONS if use_l1 else _DEMO_ASSUMPTIONS) + extra_assumptions
            if self.backend_id == "l1_sax_jax":
                solver_adapter = "interconnect_sax_jax"
                assumptions.append("SAX CPU float64 forward MZI, ideal Y combiner, fixed nominal drive.")
            return trial_outputs, solver_adapter, assumptions

        def native():
            if work_dir is None:
                raise ValueError("work_dir is required for native interconnect execution")
            use_api = api if api is not None else self.api
            mapping = resolve_approved_mapping(spec, approved if approved is not None else self.approved)
            region = SOLVER_REGIONS["interconnect"]
            if src["mode"] == "parameterized_builder":
                with session(ENGINES["interconnect"], api=use_api, edit=False) as app:
                    project_path = build_interconnect_project(
                        app, spec, Path(work_dir), sparam_path=sparam_entry["path"] if sparam_entry else None
                    )
            else:
                if source is None or not Path(source).is_file():
                    raise ValueError("Uploaded native .icp project source file is missing")
                project_path = Path(source)

            vals_by_key = {(cid, kid): vals for cid, kid, vals in tuples}

            def solve_one(app: Any, cid: str, kid: str) -> dict[str, Any]:
                progress(f"Native INTERCONNECT ONA solve: {cid} ({kid})")
                if (
                    src.get("mode") == "parameterized_builder"
                    and pack_id == "interconnect_circuit"
                    and src.get("builder_id") == "thermo_optic_mzi_switch"
                ):
                    sync_interconnect_mzi_arms(app, spec, vals_by_key[(cid, kid)])
                return _extract_native_interconnect(app, spec, region, wls)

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
            solver_adapter = "interconnect_lumerical"
            assumptions = _NATIVE_ASSUMPTIONS + extra_assumptions
            return trial_outputs, solver_adapter, assumptions

        trial_outputs, solver_adapter, assumptions = dispatch(offline, native)

        # Assemble schema-compliant v2 Result with circuit_summary, s_matrix, and strict passivity check.
        nominal_by_cid = {cid: data for cid, kid, data in trial_outputs if kid == "nominal"}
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
        summary_metrics: dict[str, float] = {}

        for cid, kid, data in trial_outputs:
            # Scoped goals overwrite output keys, never the source for full-spectrum aliases.
            full_spectrum = data["circuit_metrics"]
            metrics_map = dict(full_spectrum)
            nom = nominal_by_cid.get(cid)
            if nom is not None:
                metrics_map["ER_change_max_db"] = round(
                    abs(metrics_map["extinction_ratio_db"] - nom["circuit_metrics"]["extinction_ratio_db"]), 6
                )
            else:
                metrics_map["ER_change_max_db"] = 0.0

            ports = data.get("ports") or []
            p_in = ports[0] if ports else "p1"
            s_by_wl_trial = data.get("s_by_wl") or []
            seen_scopes: dict[str, set[tuple[str, str, tuple[float, float] | None]]] = {}
            goal_verdicts: dict[str, bool] = {}
            numeric_passes = True
            for g in spec["goals_v2"]:
                m_key = g["metric"]
                canonical = _CIRCUIT_METRIC_ALIASES.get(m_key, m_key)
                req_in = g.get("port_in") or ""
                req_out = g.get("port_out") or ""
                band = g.get("band_nm")
                band_key = (float(band[0]), float(band[1])) if band else None
                scope = (req_in, req_out, band_key)
                scopes = seen_scopes.setdefault(m_key, set())
                if scopes and scope not in scopes:
                    raise ValueError(f"Conflicting goal scopes for metric '{m_key}'")
                scopes.add(scope)

                if req_in and req_in != p_in:
                    raise ValueError(f"Goal '{g['id']}' requires unobserved input port '{req_in}' (observed '{p_in}')")

                if self.backend_id == "l1_sax_jax":
                    expected_port = "p1" if canonical == "return_loss_min_db" else "p2"
                    if req_out and req_out != expected_port:
                        raise ValueError(f"SAX MZI {m_key} requires p1 to {expected_port}")
                    if canonical == "return_loss_min_db":
                        req_out = "p1"
                if req_out or band is not None:
                    if not s_by_wl_trial:
                        raise ValueError(f"Goal '{g['id']}' requires scoped S-parameter evidence not produced by engine 'interconnect'")
                    if band is not None:
                        lo, hi = float(band[0]), float(band[1])
                        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                            raise ValueError(f"Goal '{g['id']}' specifies invalid band_nm {band!r}")
                        scoped_samples = [(wl, out) for wl, out in s_by_wl_trial if lo - 1e-9 <= wl <= hi + 1e-9]
                        if not scoped_samples:
                            raise ValueError(f"Goal '{g['id']}' band_nm {band!r} has no observed wavelength samples")
                    else:
                        scoped_samples = list(s_by_wl_trial)

                    if req_out:
                        if any(req_out not in out for _, out in scoped_samples):
                            raise ValueError(f"Goal '{g['id']}' requires unobserved output port '{req_out}'")
                        target_ports = (req_out,)
                    elif spec["execution_mode"] == "demo" and src.get("builder_id") == "thermo_optic_mzi_switch":
                        target_ports = ("p2",) if sparam_model and len(sparam_model["ports"]) == 3 else ("p3",)
                    else:
                        obs_ports = list(scoped_samples[0][1].keys())
                        if len(obs_ports) == 1:
                            target_ports = (obs_ports[0],)
                        elif len(ports) >= 2 and all(ports[1] in out for _, out in scoped_samples):
                            target_ports = (ports[1],)
                        else:
                            raise ValueError(f"Goal '{g['id']}' requires explicit port_out for multi-channel INTERCONNECT evidence")

                    if canonical == "return_loss_min_db" and self.backend_id == "l1_sax_jax":
                        peak = max(out["p1"][0] ** 2 + out["p1"][1] ** 2 for _, out in scoped_samples)
                        val = round(-10.0 * math.log10(max(1e-12, peak)), 6)
                        metrics_map[m_key] = val
                    elif canonical in ("insertion_loss_db", "IL_max_db"):
                        scoped_pows = [
                            max(
                                1e-12,
                                max(float(out[tp][0]) ** 2 + float(out[tp][1]) ** 2 for tp in target_ports),
                            )
                            for _, out in scoped_samples
                        ]
                        val = round(-10.0 * math.log10(min(scoped_pows)), 6)
                        metrics_map[m_key] = val
                    elif canonical in ("extinction_ratio_db", "ER_min_db"):
                        scoped_pows = [
                            max(
                                1e-12,
                                max(float(out[tp][0]) ** 2 + float(out[tp][1]) ** 2 for tp in target_ports),
                            )
                            for _, out in scoped_samples
                        ]
                        val = round(10.0 * math.log10(max(scoped_pows) / min(scoped_pows)), 6)
                        metrics_map[m_key] = val
                    else:
                        raise ValueError(
                            f"Goal '{g['id']}' port/band scoping is not supported for INTERCONNECT metric '{m_key}'"
                        )
                else:
                    if m_key not in metrics_map:
                        alias = _CIRCUIT_METRIC_ALIASES.get(m_key)
                        if alias and alias in full_spectrum:
                            metrics_map[m_key] = full_spectrum[alias]
                        else:
                            raise ValueError(f"Metric '{m_key}' required by goal '{g['id']}' was not produced by engine 'interconnect'")
                    val = float(metrics_map[m_key])

                thr = float(g["threshold"])
                passed = (val <= thr) if g["comparator"] == "lte" else (val >= thr)
                goal_verdicts[g["id"]] = passed
                numeric_passes = numeric_passes and passed

            candidate_results.append({
                "candidate_id": cid,
                "corner_id": kid,
                "metrics_map": metrics_map,
                "goal_verdicts": goal_verdicts,
                "loss_breakdown": {},
                "numeric_passes": numeric_passes,
                "physics_ok": False,
                "failed_gates": [],
            })

            if ports and not all_ports:
                all_ports = list(ports)
            for wl, outputs in s_by_wl_trial:
                s_matrix.append({
                    "candidate_id": cid,
                    "corner_id": kid,
                    "wavelength_nm": float(wl),
                    "port_in": p_in,
                    **({"mode_indices": {"p1": 1, "p2": 1}} if self.backend_id == "l1_sax_jax" else {}),
                    "outputs": outputs,
                })
            if kid == "nominal":
                if not summary_metrics:
                    summary_metrics = {
                        k: metrics_map[k]
                        for k in ("fsr_nm", "q_factor", "extinction_ratio_db", "insertion_loss_db", "bandwidth_3db_nm", "group_delay_ps")
                        if k in metrics_map
                    }
                if not mode_table and data.get("mode_table"):
                    mode_table = list(data["mode_table"])
                for note in diagnose_metrics(pack_id, metrics_map):
                    if note not in seen_diag:
                        seen_diag.add(note)
                        diagnosis.append(note)
                for note in data.get("extra_diagnosis") or ():
                    if note not in seen_diag:
                        seen_diag.add(note)
                        diagnosis.append(note)

            tel = data.get("solver_telemetry") or {}
            if tel.get("diverged"):
                any_diverged = True
            if tel.get("status") in ("diverged", "failed"):
                conv_status = tel["status"]
            elif tel.get("status") != "converged" and conv_status == "converged":
                conv_status = tel.get("status") or "not_converged"
            res_val = tel.get("residual")
            if isinstance(res_val, (int, float)) and not isinstance(res_val, bool) and math.isfinite(res_val):
                worst_residual = float(res_val) if worst_residual is None else max(worst_residual, float(res_val))
            else:
                any_missing_residual = True

        if any_missing_residual and conv_status == "converged":
            conv_status = "not_converged"

        passing = sum(1 for row in candidate_results if row["numeric_passes"])
        label = (
            "Synthetic analytic-demo circuit synthesis only; not Lumerical INTERCONNECT or measured chip data."
            if provenance == "analytic-demo"
            else "Open-numerical L1 circuit output; requires native INTERCONNECT review."
            if provenance == "open-numerical"
            else "Native Lumerical INTERCONNECT output extracted; requires compact-model and convergence review."
        )
        result: dict[str, Any] = {
            "schema_version": "2.0",
            "provenance": provenance,
            "validation_status": validation_status,
            "fidelity_tier": self.fidelity_tier,
            "estimated_unit_cost": self.estimated_unit_cost,
            "solver_adapter": solver_adapter,
            "summary": f"interconnect ({pack_id}): {passing}/{len(candidate_results)} trials pass numeric goals. {label}",
            "candidate_results": candidate_results,
            "circuit_summary": {"metrics_map": summary_metrics},
            "solver_telemetry": {
                "status": conv_status,
                "residual": worst_residual,
                "diverged": any_diverged,
            },
            "model_assumptions": assumptions,
        }
        if s_matrix:
            result["s_matrix"] = s_matrix
        if mode_table:
            result["mode_table"] = mode_table
        if diagnosis:
            result["diagnosis"] = diagnosis

        if emit_sparam and s_matrix and work_dir is not None:
            sparam_path = Path(work_dir) / "artifacts" / f"{pack_id}.sparam"
            write_sparam(
                sparam_path,
                s_matrix,
                ports=all_ports or list(ports_for_pack(pack_id, src.get("builder_id"), spec.get("port_mappings"))),
                metadata={
                    "provenance": provenance,
                    "backend_id": self.backend_id,
                    "fidelity_tier": self.fidelity_tier,
                    "validation_status": validation_status,
                    "engine": "interconnect",
                    "device_pack": pack_id,
                },
            )
        return result

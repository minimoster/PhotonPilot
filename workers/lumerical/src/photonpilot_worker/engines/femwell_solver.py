"""Linux-only full-vector Maxwell eigenproblem for one SOI strip cross-section."""
from __future__ import annotations

import math
import platform
import sys
from importlib.metadata import version

from ..guardrails import CATALOG, violation
from ..solvers.l1_fdms import DependencyMissing, material_indices
from .passive_common import build_v2_result, resolve_trial_tuples, wavelength_grid

PINS = {"femwell": "0.1.12", "scikit-fem": "13.1.0", "numpy": "2.5.5", "scipy": "1.18.1"}


def runtime():
    kernel = platform.release().lower()
    if sys.platform != "linux" or ("microsoft" in kernel and "wsl2" not in kernel and "microsoft-standard" not in kernel):
        raise ValueError("GUARDRAIL_REJECTED: Femwell requires Linux or WSL2")
    try:
        for name, pin in PINS.items():
            if version(name) != pin:
                raise DependencyMissing(f"dependency_missing: require {name}=={pin}")
        import numpy as np
        from skfem import Basis, ElementTriP0, MeshTri
        from femwell.maxwell.waveguide import compute_modes
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise DependencyMissing("dependency_missing: install photonpilot-worker[femwell]") from exc
    return np, Basis, ElementTriP0, MeshTri, compute_modes


def _grid_segments(size_nm, mesh_nm, margin_um):
    core_cells = math.ceil(size_nm / mesh_nm)
    pad_steps = math.ceil(math.log1p(0.15 * margin_um * 1000 / mesh_nm) / math.log(1.15))
    return core_cells, pad_steps


def _axis(np, size_nm, mesh_nm, margin_um):
    core_cells, pad_steps = _grid_segments(size_nm, mesh_nm, margin_um)
    size, step = size_nm / 1000, mesh_nm / 1000
    pad = size / 2 + np.r_[step * (1.15 ** np.arange(1, pad_steps - 1) - 1) / 0.15, margin_um]
    core = np.linspace(-size / 2, size / 2, core_cells + 1)
    return np.concatenate((-pad[::-1], core, pad))


def triangle_count(width_nm, height_nm, mesh_nm, margin_um):
    x_core, x_pad = _grid_segments(width_nm, mesh_nm, margin_um)
    z_core, z_pad = _grid_segments(height_nm, mesh_nm, margin_um)
    return 2 * (x_core + 2 * (x_pad - 1)) * (z_core + 2 * (z_pad - 1))


def section(width_nm, height_nm, wavelength_nm, mesh_nm, margin_um):
    np, Basis, ElementTriP0, MeshTri, compute_modes = runtime()
    width, height, wl = width_nm / 1000, height_nm / 1000, wavelength_nm / 1000
    si, oxide = material_indices(wl)
    mesh = MeshTri.init_tensor(*(_axis(np, length_nm, mesh_nm, margin_um)
                                 for length_nm in (width_nm, height_nm)))
    if mesh.nelements != triangle_count(width_nm, height_nm, mesh_nm, margin_um):
        raise ValueError("Unexpected Femwell cross-section mesh")
    basis = Basis(mesh, ElementTriP0(), intorder=4)
    x, z = basis.doflocs
    core = (np.abs(x) < width / 2) & (np.abs(z) < height / 2)
    epsilon = np.where(core, si**2, oxide**2)
    modes = compute_modes(basis, epsilon, wl, num_modes=2, order=1,
                          metallic_boundaries=True, solver="scipy")
    pairs = []
    for mode in modes:
        neff, te = complex(mode.n_eff), float(mode.te_fraction)
        if not (math.isfinite(neff.real) and abs(neff.imag) <= 1e-8
                and 0 < neff.real < si and 0 <= te <= 1):
            raise ValueError("Invalid Femwell eigenpair")
        pairs.append((neff.real, te))
    pairs.sort(reverse=True)
    if (len(pairs) != 2 or pairs[0][0] <= oxide or pairs[0][1] <= 0.5
            or pairs[0][0] - pairs[1][0] <= 1e-6):
        raise ValueError("No unambiguous guided TE-like mode 1")
    table = [dict(mode_index=i, neff=n, overlap=te) for i, (n, te) in enumerate(pairs, 1)]
    metrics = dict(neff=pairs[0][0], te_fraction=pairs[0][1], n_core=si, n_clad=oxide,
                   width_nm=width_nm, height_nm=height_nm, wavelength_nm=wavelength_nm,
                   mesh_nm=mesh_nm, boundary_um=margin_um, triangles=mesh.nelements,
                   fde_x_min_um=float(mesh.p[0].min()), fde_x_max_um=float(mesh.p[0].max()),
                   fde_z_min_um=float(mesh.p[1].min()), fde_z_max_um=float(mesh.p[1].max()))
    return dict(mode_table=table, fde_metrics=metrics)


def smoke():
    n = section(500, 220, 1550, 40, 1.5)["fde_metrics"]["neff"]
    if not 2.3 < n < 2.6:
        raise RuntimeError("Femwell strip smoke failed")


def solve(spec, *, cancelled=lambda: False, progress=lambda _: None, **options):
    if spec.get("solver_backend") != "l1_femwell" or violation(spec) or options.get("upstream_files"):
        raise ValueError("GUARDRAIL_REJECTED: unsupported Femwell plan")
    [(cid, kid, values)], _ = resolve_trial_tuples(spec)
    settings = spec.get("solver_settings") or {}
    grid = wavelength_grid(spec)
    if cancelled():
        raise InterruptedError("Cancelled")
    progress("Solving the 2D vector SOI strip eigenproblem")
    data = section(values.get("width", 500), values.get("height", 220), grid[len(grid) // 2],
                   settings.get("mesh_nm", 20), settings.get("boundary_um", 2))
    if cancelled():
        raise InterruptedError("Cancelled")
    return build_v2_result(
        spec, solver_adapter="mode_fde_femwell", trial_outputs=[(cid, kid, data)],
        assumptions=[
            "Linux 2D vector FEM: " + ", ".join(f"{k}={v}" for k, v in PINS.items()),
            "X/Z strip in homogeneous silica; Frey Si and Malitson silica at "
            f"{CATALOG['dispersion']['temperature_k']} K. N1/P1 triangles, PEC outer boundary (not PML).",
            "Two eigenpairs by decreasing Re(neff); overlap is transverse Ex energy fraction. "
            "Only the guided TE-like first mode at the middle grid sample is scored. "
            "No loss model or residual claim; check mesh and domain convergence independently.",
        ], emit_sparam=False)

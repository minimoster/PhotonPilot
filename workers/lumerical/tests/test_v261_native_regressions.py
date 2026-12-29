"""Offline regression tests locking in real Ansys Lumerical v261 (2026 R1) lumapi findings."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from photonpilot_worker.device_packs.builders_active import build_heat_project, build_interconnect_project
from photonpilot_worker.device_packs.builders_passive import build_passive_project
from photonpilot_worker.engines import (
    FDTDSolverAdapter,
    HeatSolverAdapter,
    InterconnectSolverAdapter,
    ModeEMESolverAdapter,
    ModeFDESolverAdapter,
    ModeVarFDTDSolverAdapter,
    read_thermal_mat,
    write_sparam,
    write_thermal_mat,
)
from photonpilot_worker.engines.fdtd_solver import _port_samples
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, validate_result_v2


class StrictV261Host:
    """Offline mock enforcing real Ansys Lumerical v261 lumapi quirks (never opens commercial hosts)."""

    _disk_store: dict[str, dict[tuple[str, str], object]] = {}

    def __init__(self, kind: str, *, hide: bool = True):
        assert hide is True
        self.kind = kind
        self.current = ""
        self.objects: dict[str, dict[str, object]] = {}
        self.values: dict[tuple[str, str], object] = {}
        self.materials: set[str] = set()
        self.eme_analysis: dict[str, object] = {}
        self.connections: list[tuple[str, str, str, str]] = []
        self.expansions: dict[str, tuple[str, str]] = {}
        self.global_source: dict[str, object] = {}
        self.global_monitor: dict[str, object] = {}
        self.saved_path: Path | None = None
        self.eme_ports = 0

    def _select_new(self, name: str, kind: str, *, fixed_name: bool = False):
        self.current = name
        self.objects[name] = {"type": kind, "name": name, "_fixed_name": fixed_name}
        self.values[(name, "name")] = name

    def get(self, prop: str):
        if prop == "name":
            return self.current
        return self.values.get((self.current, prop))

    def set(self, prop: str, value: object):
        if prop == "name":
            if self.objects.get(self.current, {}).get("_fixed_name"):
                raise RuntimeError("in set, the requested property 'name' is inactive")
            old = self.objects.pop(self.current)
            self.current = str(value)
            old["name"] = self.current
            self.objects[self.current] = old
            self.values[(self.current, "name")] = self.current
            return
        if self.kind == "DEVICE" and prop == "material" and value not in self.materials:
            raise RuntimeError(f"material {value!r} not in DEVICE model materials")
        if self.kind == "MODE" and prop == "material" and value == "TiN (Titanium Nitride)":
            raise RuntimeError("TiN (Titanium Nitride) is not in MODE optical material DB; use 'TiN - Palik'")
        if self.current == "EME" and prop in ("group spans", "cells", "subcell method"):
            if not isinstance(value, np.ndarray):
                raise RuntimeError(f"property {prop!r} requires Matrix (numpy.ndarray)")
        if self.current == "ONA_1" and prop in ("start frequency", "stop frequency"):
            if self.values.get(("ONA_1", "input parameter")) != "start and stop":
                raise RuntimeError(f"in set, the property '{prop}' is inactive")
        self.objects.setdefault(self.current, {})[prop] = value
        self.values[(self.current, prop)] = value

    def setnamed(self, name: str, prop: str, value: object):
        if name == "EME" and prop == "number of trial modes":
            raise RuntimeError("in setnamed, the requested property 'number of trial modes' was not found")
        self.objects.setdefault(name, {})[prop] = value
        self.values[(name, prop)] = value

    def getnamed(self, name: str, prop: str | None = None):
        if prop is None:
            return "\n".join(self.objects.get(name, {}).keys())
        return self.values.get((name, prop), 0.0)

    def addrect(self): self._select_new(f"rect_{len(self.objects)}", "rect")
    def addfde(self): self._select_new("FDE", "FDE", fixed_name=True)

    def addeme(self):
        self._select_new("EME", "EME", fixed_name=True)
        self.eme_ports = 2
        for i in (1, 2):
            self.objects[f"EME::Ports::port_{i}"] = {"type": "emeport"}

    def addemeport(self):
        self.eme_ports += 1
        self._select_new(f"EME::Ports::port_{self.eme_ports}", "emeport")

    def addvarfdtd(self): self._select_new("varFDTD", "varFDTD", fixed_name=True)
    def addfdtd(self): self._select_new("FDTD", "FDTD", fixed_name=True)
    def addmodesource(self): self._select_new("source", "modesource")
    def addpower(self): self._select_new(f"mon_{len(self.objects)}", "power")
    def addmodeexpansion(self): self._select_new(f"exp_{len(self.objects)}", "modeexpansion")

    def addport(self):
        if self.kind != "FDTD":
            raise RuntimeError("addport is not a valid function or variable name")
        self._select_new(f"FDTD::ports::port_{len(self.objects)}", "port")

    def setexpansion(self, name: str, monitor: str):
        self.expansions[self.current] = (name, monitor)

    def setglobalsource(self, prop: str, value: object):
        self.global_source[prop] = value

    def setglobalmonitor(self, prop: str, value: object):
        self.global_monitor[prop] = value

    def addmodelmaterial(self):
        self._select_new(f"mat_{len(self.objects)}", "modelmaterial")

    def addmaterialproperties(self, domain: str, mat_name: str):
        if domain == "HT" and mat_name == "TiN (Titanium Nitride)":
            raise RuntimeError("Could not find TiN (Titanium Nitride) in thermal materials database")
        self.materials.add(self.current)

    def addheatsolver(self): self._select_new("HEAT", "HEAT", fixed_name=True)
    def addtemperaturebc(self): self._select_new("HEAT::temperature", "temperaturebc")
    def adduniformheat(self): self._select_new("HEAT::uniform_heat", "uniformheat")
    def addtemperaturemonitor(self): self._select_new("HEAT::monitor", "temperaturemonitor")

    def addelement(self, element_type: str):
        if element_type == "Optical Phase Shifter":
            raise RuntimeError("failed to create element 'Optical Phase Shifter'")
        self._select_new(f"el_{len(self.objects)}", element_type)

    def connect(self, a: str, pa: str, b: str, pb: str):
        self.connections.append((a, pa, b, pb))

    def save(self, filename: str):
        self.saved_path = Path(filename)
        self.saved_path.write_bytes(b"v261-strict-mock")
        self._disk_store[str(self.saved_path.resolve())] = dict(self.values)

    def load(self, filename: str):
        self.saved_path = Path(filename)
        saved = self._disk_store.get(str(self.saved_path.resolve()))
        if saved:
            self.values.update(saved)

    def switchtolayout(self):
        pass

    def close(self):
        pass

    def run(self):
        pass

    def findmodes(self):
        return 2.0

    def setanalysis(self, _k: str, _v: object):
        pass

    def selectmode(self, _m: int):
        pass

    def frequencysweep(self):
        pass

    def setemeanalysis(self, k: str, v: object):
        self.eme_analysis[k] = v

    def emepropagate(self):
        pass

    def emesweep(self, _kind: str):
        pass

    def getemesweep(self, _name: str):
        # Descending wavelength array to verify ascending sort.
        return {
            "wavelength": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
            "s11": np.array([0.01 + 0j, 0.01 + 0j, 0.01 + 0j]),
            "s21": np.array([0.66 + 0.05j, 0.67 + 0.04j, 0.65 + 0.06j]),
            "s31": np.array([0.66 + 0.05j, 0.67 + 0.04j, 0.65 + 0.06j]),
        }

    def getdata(self, obj: str, prop: str):
        if obj == "frequencysweep":
            if prop == "vg":
                return np.array([[7.10e7], [7.09e7], [7.08e7]])
            raise RuntimeError(f"missing {prop}")
        if obj.endswith("mode1"):
            if prop == "neff":
                return np.array([[2.438 + 0j]])
            if prop == "ng":
                return np.array([[4.22]])
            if prop == "loss":
                return 0.0
            if prop == "TE polarization fraction":
                return 0.99
            if prop == "mode effective area":
                return 0.18e-12
            if prop in ("Ex", "Ey", "Ez"):
                arr = np.zeros((9, 1, 9, 1), dtype=complex)
                arr[4, 0, 4, 0] = 1.0 if prop == "Ex" else 0.0
                arr[0, 0, 4, 0] = 1e-3 if prop == "Ex" else 0.0  # boundary tail = 1e-6
                return arr
            raise RuntimeError(f"d-card {obj} does not contain {prop}")
        if obj.endswith("mode2"):
            if prop == "neff":
                return np.array([[1.78 + 0j]])
            if prop == "TE polarization fraction":
                return 0.02
            raise RuntimeError(f"d-card {obj} does not contain {prop}")
        raise RuntimeError(f"unknown object {obj}")

    def getresult(self, obj: str, dataset: str):
        if obj == "EME" and dataset == "user s matrix":
            return np.array([[0.01 + 0j, 0.67 + 0j, 0.67 + 0j], [0.67 + 0j, 0j, 0j], [0.67 + 0j, 0j, 0j]])
        if obj == "EME::Cells::cell_1" and dataset == "neff":
            return {"neff": np.array([[2.79 + 0j], [2.51 + 0j]])}
        if obj in ("FDTD", "varFDTD") and dataset == "status":
            return 2.0
        if obj.startswith("exp_") and dataset == "expansion for port":
            is_in = obj.endswith("p1")
            return {
                "lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
                "a": np.array([[0.68 + 0.01j], [0.69 + 0.01j], [0.68 - 0.01j]]),
                "b": np.array([[0.01 + 0j], [0.01 + 0j], [0.01 + 0j]]) if is_in else np.array([[0j], [0j], [0j]]),
            }
        if obj.startswith("FDTD::ports::") and dataset == "S":
            port = obj.split("::")[-1]
            vals = [0.01 + 0j] * 3 if port == "p1" else ([0.01 + 0j] * 3 if port == "p2" else [0.65 + 0.02j, 0.66 + 0.02j, 0.65 + 0.01j])
            return {"lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]), "n": np.array([[1.0]]), "S": np.array([[v] for v in vals])}
        if obj.startswith("FDTD::ports::") and dataset == "T":
            return {"lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]), "T": np.array([0.43, 0.44, 0.43])}
        if obj.startswith("FDTD::ports::") and dataset == "neff":
            return {"neff": np.array([[2.78 + 0j], [2.79 + 0j], [2.80 + 0j]])}
        if obj == "HEAT::thermal_monitor" and dataset == "temperature":
            xs, zs = np.meshgrid(np.linspace(-21e-6, 21e-6, 15), np.linspace(-4e-6, 2.5e-6, 9))
            x_flat = xs.ravel()
            z_flat = zs.ravel()
            # Realistic localized heater profile centered at (5 um, 1 um) with bottom sink at z=-4 um.
            t_flat = 300.0 + 22.0 * np.exp(-((x_flat - 5e-6) ** 2) / (3e-6) ** 2 - ((z_flat - 1e-6) ** 2) / (1.5e-6) ** 2)
            t_flat[z_flat <= -3.99e-6] = 300.0
            return {
                "x": x_flat.reshape(-1, 1, 1),
                "z": z_flat.reshape(-1, 1, 1),
                "T": t_flat.reshape(-1, 1, 1),
                "connectivity": np.array([[0, 1, 2]]),
            }
        if obj == "ONA_1":
            if dataset == "input 1/mode 1/transmission":
                return {
                    "wavelength": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
                    "TE0 transmission": np.array([0.85 + 0.05j, 0.87 + 0.02j, 0.86 - 0.03j]),
                    "Lumerical_dataset": {"attributes": ["TE0 transmission"]},
                }
            if dataset == "input 1/mode 1/group delay":
                return {"TE group delay (s)": np.array([-1.2e-12, -1.2e-12, -1.2e-12])}
            raise RuntimeError(f"dataset {dataset} not available on non-resonant ONA")
        raise RuntimeError(f"missing {obj}:{dataset}")


def _make_api():
    return SimpleNamespace(
        MODE=lambda hide=True: StrictV261Host("MODE", hide=hide),
        FDTD=lambda hide=True: StrictV261Host("FDTD", hide=hide),
        DEVICE=lambda hide=True: StrictV261Host("DEVICE", hide=hide),
        INTERCONNECT=lambda hide=True: StrictV261Host("INTERCONNECT", hide=hide),
    )


class V261NativeRegressionsTest(unittest.TestCase):
    def test_fdtd_port_samples_sorts_descending_wavelength_strictly(self):
        grid = [1545.0, 1550.0, 1555.0]
        res = {
            "lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
            "n": np.array([[1.0]]),
            "S": np.array([[0.3 + 0j], [0.2 + 0j], [0.1 + 0j]]),
        }
        samples = _port_samples(res, "S", grid, "p2", mode=1)
        self.assertEqual(samples, [[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]])
        bad = dict(res, **{"lambda": np.array([[1.555e-6], [1.549e-6], [1.545e-6]])})
        with self.assertRaisesRegex(ValueError, "wavelength grid mismatch"):
            _port_samples(bad, "S", grid, "p2", mode=1)

    def test_mode_fde_v261_missing_optional_fields_vg_and_field_tail(self):
        spec = {
            "version": "2.0",
            "template": "universal-lumerical-v2",
            "execution_mode": "lumerical",
            "fidelity_tier": "L2_high_fidelity_lumerical",
            "solver_backend": "l2_lumerical_native",
            "max_cost_units": 100,
            "engine": "mode_fde",
            "device_pack": "strip_waveguide",
            "project_source": {"mode": "parameterized_builder", "builder_id": "strip", "stack_id": "soi_220nm"},
            "wavelength_nm": {"start": 1545.0, "stop": 1555.0, "points": 3},
            "parameters": [{"name": "width", "target_object": "core", "property": "x span", "unit": "nm", "bounds": [300, 3000]}],
            "candidates": [{"id": "c0", "values": {"width": 500.0}}],
            "corners": [{"id": "nominal", "offsets": {}}],
            "max_trials": 1,
            "goals_v2": [{"id": "g1", "metric": "neff", "comparator": "gte", "threshold": 2.0}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = ModeFDESolverAdapter(api=_make_api()).run(spec, work_dir=Path(tmp))
            res = attach_evidence_v2(spec, res)
            validate_result_v2(res, spec)
            m = res["candidate_results"][0]["metrics_map"]
            self.assertAlmostEqual(m["neff"], 2.438, places=3)
            self.assertAlmostEqual(m["ng"], 299792458.0 / 7.09e7, places=3)
            self.assertAlmostEqual(m["boundary_tail_fraction"], 1e-6, places=7)
            self.assertAlmostEqual(m["mode_area_um2"], 0.18, places=3)

    def test_mode_eme_varfdtd_and_fdtd_v261_strict_hosts(self):
        api = _make_api()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. MODE EME 1x2 MMI with numpy Matrix group spans + wavelength sweep
            eme_spec = {
                "version": "2.0",
                "template": "universal-lumerical-v2",
                "execution_mode": "lumerical",
                "fidelity_tier": "L2_high_fidelity_lumerical",
                "solver_backend": "l2_lumerical_native",
                "max_cost_units": 100,
                "engine": "mode_eme",
                "device_pack": "mmi_splitter",
                "solver_settings": {"num_modes": 16},
                "project_source": {"mode": "parameterized_builder", "builder_id": "mmi_1x2", "stack_id": "soi_220nm"},
                "wavelength_nm": {"start": 1545.0, "stop": 1555.0, "points": 3},
                "parameters": [{"name": "mmi_length", "target_object": "mmi_body", "property": "x span", "unit": "um", "bounds": [10, 200]}],
                "candidates": [{"id": "c0", "values": {"mmi_length": 32.5}}],
                "corners": [{"id": "nominal", "offsets": {}}],
                "max_trials": 1,
                "goals_v2": [{"id": "g1", "metric": "IL_max_db", "comparator": "lte", "threshold": 4.0}],
            }
            eme_res = attach_evidence_v2(eme_spec, ModeEMESolverAdapter(api=api).run(eme_spec, work_dir=root / "eme"))
            validate_result_v2(eme_res, eme_spec)
            self.assertEqual(eme_res["physics_status"], "needs_review")
            self.assertAlmostEqual(eme_res["mode_table"][0]["neff"], 2.79, places=3)

            # 2. MODE varFDTD without addport (uses addmodesource + addpower + addmodeexpansion)
            var_spec = dict(eme_spec, engine="mode_varfdtd")
            var_dir = root / "varfdtd"
            var_dir.mkdir()
            (var_dir / "mmi_splitter_mmi_1x2_soi_220nm_p0.log").write_text(
                "100% complete. Auto Shutoff: 8.5e-06\nCompleted 400 iterations, or 1.2e-13s of Simulation Time\n",
                encoding="utf-8",
            )
            var_res = attach_evidence_v2(var_spec, ModeVarFDTDSolverAdapter(api=api).run(var_spec, work_dir=var_dir))
            validate_result_v2(var_res, var_spec)
            self.assertEqual(var_res["solver_telemetry"]["status"], "converged")
            self.assertAlmostEqual(var_res["solver_telemetry"]["residual"], 8.5e-6)

            # 3. FDTD 2x2 MMI with descending lambda + _p0.log shutoff readback
            fdtd_spec = dict(
                eme_spec,
                engine="fdtd",
                project_source={"mode": "parameterized_builder", "builder_id": "mmi_2x2", "stack_id": "soi_220nm"},
            )
            fdtd_dir = root / "fdtd"
            fdtd_dir.mkdir()
            (fdtd_dir / "mmi_splitter_mmi_2x2_soi_220nm_p0.log").write_text(
                "100% complete. Auto Shutoff: 7.2e-06\nCompleted 900 iterations, or 9.0e-13s of Simulation Time\n",
                encoding="utf-8",
            )
            fdtd_res = attach_evidence_v2(fdtd_spec, FDTDSolverAdapter(api=api).run(fdtd_spec, work_dir=fdtd_dir))
            validate_result_v2(fdtd_res, fdtd_spec)
            self.assertEqual(fdtd_res["solver_telemetry"]["status"], "converged")
            self.assertAlmostEqual(fdtd_res["solver_telemetry"]["residual"], 7.2e-6)

    def test_heat_fem_resampling_and_interconnect_ona_order_v261(self):
        api = _make_api()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            heat_spec = {
                "version": "2.0",
                "template": "universal-lumerical-v2",
                "execution_mode": "lumerical",
                "fidelity_tier": "L2_high_fidelity_lumerical",
                "solver_backend": "l2_lumerical_native",
                "max_cost_units": 100,
                "engine": "heat",
                "device_pack": "thermal_phase_shifter",
                "project_source": {"mode": "parameterized_builder", "builder_id": "tin_top_heater", "stack_id": "soi_220nm"},
                "solver_settings": {"thermal_margin_um": 16},
                "parameters": [{"name": "heater_power_mw", "target_object": "HEAT::heater_power", "property": "total power", "unit": "mW", "bounds": [0.5, 200.0]}],
                "candidates": [{"id": "c0", "values": {"heater_power_mw": 15.0}}],
                "corners": [{"id": "nominal", "offsets": {}}],
                "max_trials": 1,
                "goals_v2": [{"id": "g1", "metric": "max_t_heater_k", "comparator": "lte", "threshold": 750.0}],
            }
            heat_res = attach_evidence_v2(heat_spec, HeatSolverAdapter(api=api).run(heat_spec, work_dir=root / "heat"))
            validate_result_v2(heat_res, heat_spec)
            self.assertTrue(heat_res["thermal_summary"]["domain_ok"])
            mat = read_thermal_mat(root / "heat" / "artifacts" / "thermal_phase_shifter.mat")
            self.assertAlmostEqual(round(mat["max_k"], 4), heat_res["thermal_summary"]["max_k"], places=4)

            # INTERCONNECT with strict ONA input parameter ordering + TE0 transmission attribute
            sp = root / "mmi.sparam"
            write_sparam(
                sp,
                [
                    {"candidate_id": "c0", "corner_id": "nominal", "wavelength_nm": wl, "port_in": "p1",
                     "outputs": {"p1": [0.01, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]}}
                    for wl in (1545.0, 1550.0, 1555.0)
                ],
                ports=["p1", "p2", "p3"],
            )
            icp_spec = {
                "version": "2.0",
                "template": "universal-lumerical-v2",
                "execution_mode": "lumerical",
                "fidelity_tier": "L2_high_fidelity_lumerical",
                "solver_backend": "l2_lumerical_native",
                "max_cost_units": 100,
                "engine": "interconnect",
                "device_pack": "interconnect_circuit",
                "project_source": {"mode": "parameterized_builder", "builder_id": "thermo_optic_mzi_switch", "stack_id": "soi_220nm"},
                "wavelength_nm": {"start": 1545.0, "stop": 1555.0, "points": 3},
                "upstream_artifacts": [{"role": "sparam_compact_model", "asset_id": "mmi", "sha256": ""}],
                "parameters": [{"name": "arm_length_um", "target_object": "wg_arm_1", "property": "length", "unit": "um", "bounds": [10, 5000]}],
                "candidates": [{"id": "c0", "values": {"arm_length_um": 200.0}}],
                "corners": [{"id": "nominal", "offsets": {}}],
                "max_trials": 1,
                "goals_v2": [{"id": "g1", "metric": "insertion_loss_db", "comparator": "lte", "threshold": 4.0}],
            }
            icp_res = attach_evidence_v2(
                icp_spec,
                InterconnectSolverAdapter(api=api).run(icp_spec, work_dir=root / "icp", upstream_files={"mmi": sp}),
            )
            validate_result_v2(icp_res, icp_spec)
            self.assertEqual(icp_res["physics_status"], "needs_review")
            self.assertLess(icp_res["candidate_results"][0]["metrics_map"]["insertion_loss_db"], 2.0)


if __name__ == "__main__":
    unittest.main()

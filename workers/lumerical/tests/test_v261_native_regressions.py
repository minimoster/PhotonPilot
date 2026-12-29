"""Offline regression tests locking in real Ansys Lumerical v261 (2026 R1) lumapi findings."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from photonpilot_worker.engines import (
    FDTDSolverAdapter,
    HeatSolverAdapter,
    InterconnectSolverAdapter,
    ModeEMESolverAdapter,
    ModeFDESolverAdapter,
    ModeVarFDTDSolverAdapter,
    read_thermal_mat,
    write_sparam,
)
from photonpilot_worker.engines.fdtd_solver import _port_power_samples, _port_samples
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, validate_result_v2


class StrictV261Host:
    """Offline mock enforcing real Ansys Lumerical v261 lumapi quirks (never opens commercial hosts)."""

    _disk_store: dict[str, tuple[dict[str, dict[str, object]], dict[tuple[str, str], object]]] = {}
    _eme_group_spans_seen: list[list[float]] = []

    def __init__(self, kind: str, *, hide: bool = True, config: dict | None = None):
        assert hide is True
        self.kind = kind
        self.cfg = dict(config or {})
        self.current = ""
        self.current_parent = ""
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
        if kind == "DEVICE":
            self.objects["simulation region"] = {"type": "simregion", "name": "simulation region"}

    def _select_new(self, name: str, kind: str, *, fixed_name: bool = False, parent: str = ""):
        self.current = name
        self.current_parent = parent
        self.objects[name] = {"type": kind, "name": name, "_fixed_name": fixed_name}
        self.values[(name, "name")] = name
        if parent:
            scoped = f"{parent}::{name}"
            self.objects[scoped] = self.objects[name]
            self.values[(scoped, "name")] = name

    def get(self, prop: str):
        if prop == "name":
            return self.current
        return self.values.get((self.current, prop))

    def set(self, prop: str, value: object):
        if prop == "name":
            if self.objects.get(self.current, {}).get("_fixed_name"):
                raise RuntimeError("in set, the requested property 'name' is inactive")
            old_name = self.current
            old = self.objects.pop(old_name)
            if self.current_parent:
                self.objects.pop(f"{self.current_parent}::{old_name}", None)
            self.current = str(value)
            old["name"] = self.current
            self.objects[self.current] = old
            self.values[(self.current, "name")] = self.current
            if self.current_parent:
                scoped = f"{self.current_parent}::{self.current}"
                self.objects[scoped] = old
                self.values[(scoped, "name")] = self.current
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
        if self.current_parent:
            self.values[(f"{self.current_parent}::{self.current}", prop)] = value

    def setnamed(self, name: str, prop: str, value: object):
        if name not in self.objects:
            raise RuntimeError(f"In setnamed, no items matching the name '{name}' can be found")
        if name == "EME" and prop == "number of trial modes":
            raise RuntimeError("in setnamed, the requested property 'number of trial modes' was not found")
        if name == "EME" and prop in ("group spans", "cells", "subcell method") and not isinstance(value, np.ndarray):
            raise RuntimeError(f"property {prop!r} requires Matrix (numpy.ndarray)")
        self.objects[name][prop] = value
        self.values[(name, prop)] = value
        if name == "EME" and prop == "group spans":
            self._eme_group_spans_seen.append([float(x) for x in value.tolist()])

    def getnamed(self, name: str, prop: str | None = None):
        if name not in self.objects:
            raise RuntimeError(f"In getnamed, no items matching the name '{name}' can be found")
        if prop is None:
            return "\n".join(self.objects[name].keys())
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

    def addfdtd(self):
        self._select_new("FDTD", "FDTD", fixed_name=True)
        self.objects["FDTD::ports"] = {"type": "ports"}

    def addmodesource(self): self._select_new("source", "modesource")
    def addpower(self): self._select_new(f"mon_{len(self.objects)}", "power")
    def addmodeexpansion(self): self._select_new(f"exp_{len(self.objects)}", "modeexpansion")

    def addport(self):
        if self.kind != "FDTD":
            raise RuntimeError("addport is not a valid function or variable name")
        self.objects.setdefault("FDTD::ports", {"type": "ports"})
        self._select_new(f"port_{len(self.objects)}", "port", parent="FDTD::ports")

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
    def addtemperaturebc(self): self._select_new("temperature", "temperaturebc", parent="HEAT")
    def adduniformheat(self): self._select_new("uniform heat", "uniformheat", parent="HEAT")
    def addtemperaturemonitor(self): self._select_new("monitor", "temperaturemonitor", parent="HEAT")

    def addelement(self, element_type: str):
        if element_type == "Optical Phase Shifter":
            raise RuntimeError("failed to create element 'Optical Phase Shifter'")
        self._select_new(f"el_{len(self.objects)}", element_type)

    def connect(self, a: str, pa: str, b: str, pb: str):
        self.connections.append((a, pa, b, pb))

    def save(self, filename: str):
        self.saved_path = Path(filename)
        self.saved_path.write_bytes(b"v261-strict-mock")
        self._disk_store[str(self.saved_path.resolve())] = (deepcopy(self.objects), dict(self.values))

    def load(self, filename: str):
        self.saved_path = Path(filename)
        saved = self._disk_store.get(str(self.saved_path.resolve()))
        if saved:
            objs, vals = saved
            self.objects.update(deepcopy(objs))
            self.values.update(vals)

    def switchtolayout(self):
        pass

    def close(self):
        pass

    def run(self):
        # Emit realistic *_p0.log during run() when configured, just like real Lumerical.
        log_text = self.cfg.get("p0_log")
        if log_text is not None and self.saved_path is not None:
            (self.saved_path.parent / f"{self.saved_path.stem}_p0.log").write_text(log_text, encoding="utf-8")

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
        if "eme_sweep" in self.cfg:
            return self.cfg["eme_sweep"]
        return {
            "wavelength": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
            "s11": np.array([0.01 + 0j, 0.01 + 0j, 0.01 + 0j]),
            "s21": np.array([0.66 + 0.05j, 0.67 + 0.04j, 0.65 + 0.06j]),
            "s31": np.array([0.66 + 0.05j, 0.67 + 0.04j, 0.65 + 0.06j]),
        }

    def getdata(self, obj: str, prop: str):
        if obj == "frequencysweep":
            if prop == "vg":
                if "fde_vg" in self.cfg:
                    return self.cfg["fde_vg"]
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
            if "status_exc" in self.cfg:
                raise RuntimeError(self.cfg["status_exc"])
            return self.cfg.get("status_code", 2.0)
        if obj.startswith("exp_") and dataset == "expansion for port":
            port = obj.split("_", 1)[1]
            if port in self.cfg.get("varfdtd_missing_ports", ()):
                raise RuntimeError(f"missing {obj}")
            if "varfdtd_exp_override" in self.cfg and port in self.cfg["varfdtd_exp_override"]:
                return self.cfg["varfdtd_exp_override"][port]
            lam = self.cfg.get("varfdtd_lambda", np.array([[1.555e-6], [1.550e-6], [1.545e-6]]))
            if port == "p1":
                return {"lambda": lam, "a": np.array([[0.99 + 0j]] * 3), "b": np.array([[0.01 + 0j]] * 3)}
            if port == "p2" and self.cfg.get("four_port"):
                # Left-side adjacent port p2: exiting wave is 'b' (tiny), 'a' deliberately huge to catch wrong-side bugs.
                return {"lambda": lam, "a": np.array([[0.95 + 0j]] * 3), "b": np.array([[0.02 + 0.01j]] * 3)}
            return {
                "lambda": lam,
                "a": np.array([[0.68 + 0.01j], [0.69 + 0.01j], [0.68 - 0.01j]]),
                "b": np.array([[0j], [0j], [0j]]),
            }
        if obj.startswith("FDTD::ports::") and dataset == "S":
            port = obj.split("::")[-1]
            vals = [0.01 + 0j] * 3 if port in ("p1", "p2") else [0.65 + 0.02j, 0.66 + 0.02j, 0.65 + 0.01j]
            return {"lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]), "n": np.array([[1.0]]), "S": np.array([[v] for v in vals])}
        if obj.startswith("FDTD::ports::") and dataset == "T":
            return {"lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]), "T": np.array([0.43, 0.44, 0.43])}
        if obj.startswith("FDTD::ports::") and dataset == "neff":
            return {"neff": np.array([[2.78 + 0j], [2.79 + 0j], [2.80 + 0j]])}
        if obj == "HEAT::thermal_monitor" and dataset == "temperature":
            xs, zs = np.meshgrid(np.linspace(-21e-6, 21e-6, 15), np.linspace(-4e-6, 2.5e-6, 9))
            x_flat = xs.ravel()
            z_flat = zs.ravel()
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
                if self.cfg.get("icp_fail"):
                    raise RuntimeError("ONA transmission failed")
                if "icp_tr" in self.cfg:
                    return self.cfg["icp_tr"]
                return {
                    "wavelength": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
                    "TE0 transmission": np.array([0.85 + 0.05j, 0.87 + 0.02j, 0.86 - 0.03j]),
                    "Lumerical_dataset": {"attributes": ["TE0 transmission"]},
                }
            if dataset == "input 1/mode 1/group delay":
                return {"TE group delay (s)": np.array([-1.2e-12, -1.2e-12, -1.2e-12])}
            raise RuntimeError(f"dataset {dataset} not available on non-resonant ONA")
        raise RuntimeError(f"missing {obj}:{dataset}")


def _make_api(**config):
    return SimpleNamespace(
        MODE=lambda hide=True: StrictV261Host("MODE", hide=hide, config=config),
        FDTD=lambda hide=True: StrictV261Host("FDTD", hide=hide, config=config),
        DEVICE=lambda hide=True: StrictV261Host("DEVICE", hide=hide, config=config),
        INTERCONNECT=lambda hide=True: StrictV261Host("INTERCONNECT", hide=hide, config=config),
    )


def _mmi_spec(engine: str, builder_id: str = "mmi_1x2", **extra) -> dict:
    spec = {
        "version": "2.0",
        "template": "universal-lumerical-v2",
        "execution_mode": "lumerical",
        "fidelity_tier": "L2_high_fidelity_lumerical",
        "solver_backend": "l2_lumerical_native",
        "max_cost_units": 100,
        "engine": engine,
        "device_pack": "mmi_splitter",
        "project_source": {"mode": "parameterized_builder", "builder_id": builder_id, "stack_id": "soi_220nm"},
        "wavelength_nm": {"start": 1545.0, "stop": 1555.0, "points": 3},
        "parameters": [{"name": "mmi_length", "target_object": "mmi_body", "property": "x span", "unit": "um", "bounds": [10, 200]}],
        "candidates": [{"id": "c0", "values": {"mmi_length": 32.5}}],
        "corners": [{"id": "nominal", "offsets": {}}],
        "max_trials": 1,
        "goals_v2": [{"id": "g1", "metric": "IL_max_db", "comparator": "lte", "threshold": 4.0}],
    }
    spec.update(extra)
    return spec


def _heat_spec() -> dict:
    return {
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


def _icp_spec(sp_sha: str) -> dict:
    return {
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
        "upstream_artifacts": [{"role": "sparam_compact_model", "asset_id": "mmi", "sha256": sp_sha}],
        "parameters": [{"name": "arm_length_um", "target_object": "wg_arm_1", "property": "length", "unit": "um", "bounds": [10, 5000]}],
        "candidates": [{"id": "c0", "values": {"arm_length_um": 200.0}}],
        "corners": [{"id": "nominal", "offsets": {}}],
        "max_trials": 1,
        "goals_v2": [{"id": "g1", "metric": "insertion_loss_db", "comparator": "lte", "threshold": 4.0}],
    }


class V261NativeRegressionsTest(unittest.TestCase):
    def test_fdtd_port_samples_descending_wavelength_and_exact_power_precision(self):
        grid = [1545.0, 1550.0, 1555.0]
        res = {
            "lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
            "n": np.array([[1.0]]),
            "S": np.array([[0.3 + 0j], [0.2 + 0j], [0.1 + 0j]]),
        }
        self.assertEqual(_port_samples(res, "S", grid, "p2", mode=1), [[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]])
        bad = dict(res, **{"lambda": np.array([[1.555e-6], [1.549e-6], [1.545e-6]])})
        with self.assertRaisesRegex(ValueError, "wavelength grid mismatch"):
            _port_samples(bad, "S", grid, "p2", mode=1)
        # Direct scalar T power validation avoids sqrt(v)**2 1-ULP drift.
        exact_t = [0.3, 0.4312345678901234, 0.7]
        t_res = {"lambda": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]), "T": np.array(list(reversed(exact_t)))}
        self.assertEqual(_port_power_samples(t_res, "T", grid, "p3"), exact_t)

    def test_mode_fde_v261_fields_empty_vg_and_hot_mode_without_addtemperature(self):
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
            root = Path(tmp)
            res = attach_evidence_v2(spec, ModeFDESolverAdapter(api=_make_api()).run(spec, work_dir=root / "fde1"))
            validate_result_v2(res, spec)
            m = res["candidate_results"][0]["metrics_map"]
            self.assertAlmostEqual(m["neff"], 2.438, places=3)
            self.assertAlmostEqual(m["ng"], 299792458.0 / 7.09e7, places=3)
            self.assertAlmostEqual(m["boundary_tail_fraction"], 1e-6, places=7)
            self.assertAlmostEqual(m["mode_area_um2"], 0.18, places=3)

            # Empty vg array from frequencysweep must not raise IndexError.
            res_empty_vg = ModeFDESolverAdapter(api=_make_api(fde_vg=np.array([]))).run(spec, work_dir=root / "fde_empty_vg")
            self.assertAlmostEqual(res_empty_vg["candidate_results"][0]["metrics_map"]["ng"], 4.22, places=2)

            # Cross-engine HEAT -> MODE FDE hot_mode chain without addtemperature() on MODE host.
            h_spec = _heat_spec()
            HeatSolverAdapter(api=_make_api(p0_log="heat_residual: 1e-7\n")).run(h_spec, work_dir=root / "heat")
            mat_path = root / "heat" / "artifacts" / "thermal_phase_shifter.mat"
            mat_sha = hashlib.sha256(mat_path.read_bytes()).hexdigest()
            hot_spec = {
                "version": "2.0",
                "template": "universal-lumerical-v2",
                "execution_mode": "lumerical",
                "fidelity_tier": "L2_high_fidelity_lumerical",
                "solver_backend": "l2_lumerical_native",
                "max_cost_units": 100,
                "engine": "mode_fde",
                "device_pack": "thermal_phase_shifter",
                "project_source": {"mode": "parameterized_builder", "builder_id": "tin_top_heater", "stack_id": "soi_220nm"},
                "wavelength_nm": {"start": 1545.0, "stop": 1555.0, "points": 3},
                "upstream_artifacts": [{"role": "temperature_map", "asset_id": "heater", "sha256": mat_sha}],
                "parameters": [{"name": "waveguide_width_um", "target_object": "wg_core", "property": "x span", "unit": "um", "bounds": [0.2, 4.0]}],
                "candidates": [{"id": "c0", "values": {"waveguide_width_um": 0.5}}],
                "corners": [{"id": "nominal", "offsets": {}}],
                "max_trials": 1,
                "goals_v2": [{"id": "g1", "metric": "neff", "comparator": "gte", "threshold": 2.0}],
            }
            hot_res = attach_evidence_v2(
                hot_spec,
                ModeFDESolverAdapter(api=_make_api()).run(hot_spec, work_dir=root / "hot", upstream_files={"heater": mat_path}),
            )
            validate_result_v2(hot_res, hot_spec)
            self.assertGreater(hot_res["candidate_results"][0]["metrics_map"]["delta_neff"], 0.0)
            self.assertTrue(hot_res["thermal_summary"]["domain_ok"])

    def test_fdtd_and_varfdtd_scalar_status_codes_stale_log_and_no_fabricated_residual(self):
        for engine, adapter_cls, builder in (
            ("fdtd", FDTDSolverAdapter, "mmi_2x2"),
            ("mode_varfdtd", ModeVarFDTDSolverAdapter, "mmi_1x2"),
        ):
            spec = _mmi_spec(engine, builder)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)

                # status=0 (layout mode / did not run) must raise ValueError.
                with self.assertRaisesRegex(ValueError, "status=0"):
                    adapter_cls(api=_make_api(status_code=0.0)).run(spec, work_dir=root / "st0")

                # status=1 (time limit reached) with residual <= 1e-3 MUST stay not_converged / needs_review!
                r1 = attach_evidence_v2(
                    spec,
                    adapter_cls(api=_make_api(status_code=1.0, p0_log="Auto Shutoff: 5.0e-05\n")).run(spec, work_dir=root / "st1_log"),
                )
                self.assertEqual(r1["solver_telemetry"]["status"], "not_converged")
                self.assertAlmostEqual(r1["solver_telemetry"]["residual"], 5e-5)
                self.assertEqual(r1["evidence_bundle"]["gates"][0]["status"], "needs_review")

                # status=1 with missing _p0.log MUST keep residual=None (never fabricate 4e-6/5e-6).
                r1_nolog = attach_evidence_v2(
                    spec,
                    adapter_cls(api=_make_api(status_code=1.0)).run(spec, work_dir=root / "st1_nolog"),
                )
                self.assertIsNone(r1_nolog["solver_telemetry"]["residual"])
                self.assertEqual(r1_nolog["solver_telemetry"]["status"], "not_converged")
                self.assertEqual(r1_nolog["evidence_bundle"]["gates"][0]["status"], "needs_review")

                # status=2 with missing _p0.log MUST keep residual=None (never fabricate 4e-6/5e-6).
                r2_nolog = attach_evidence_v2(
                    spec,
                    adapter_cls(api=_make_api(status_code=2.0)).run(spec, work_dir=root / "st2_nolog"),
                )
                self.assertIsNone(r2_nolog["solver_telemetry"]["residual"])
                self.assertEqual(r2_nolog["solver_telemetry"]["status"], "not_converged")
                self.assertEqual(r2_nolog["evidence_bundle"]["gates"][0]["status"], "needs_review")

                # Stale _p0.log written before run() MUST be deleted so an unlogged run never inherits 1e-6.
                stale_dir = root / "stale"
                stale_dir.mkdir()
                stem = f"mmi_splitter_{builder}_soi_220nm"
                (stale_dir / f"{stem}_p0.log").write_text("Auto Shutoff: 1.0e-06\n", encoding="utf-8")
                r_stale = attach_evidence_v2(
                    spec,
                    adapter_cls(api=_make_api(status_code=2.0, p0_log=None)).run(spec, work_dir=stale_dir),
                )
                self.assertIsNone(r_stale["solver_telemetry"]["residual"])
                self.assertEqual(r_stale["evidence_bundle"]["gates"][0]["status"], "needs_review")

                # status=2 with converged _p0.log passes solver_convergence.
                r2_ok = attach_evidence_v2(
                    spec,
                    adapter_cls(
                        api=_make_api(
                            status_code=2.0,
                            p0_log="100% complete. Auto Shutoff: 7.2e-06\nCompleted 900 iterations, or 9.0e-13s of Simulation Time\n",
                        )
                    ).run(spec, work_dir=root / "st2_ok"),
                )
                self.assertEqual(r2_ok["solver_telemetry"]["status"], "converged")
                self.assertAlmostEqual(r2_ok["solver_telemetry"]["residual"], 7.2e-6)
                self.assertEqual(r2_ok["evidence_bundle"]["gates"][0]["status"], "pass")

                # status=3 (diverged) -> physically_invalid + solver_convergence fail.
                r3 = attach_evidence_v2(
                    spec,
                    adapter_cls(api=_make_api(status_code=3.0)).run(spec, work_dir=root / "st3"),
                )
                self.assertTrue(r3["solver_telemetry"]["diverged"])
                self.assertEqual(r3["physics_status"], "physically_invalid")
                self.assertEqual(r3["candidate_results"][0]["failed_gates"], ["solver_convergence"])

    def test_varfdtd_four_port_directions_grid_mismatch_and_no_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 4-port mmi_2x2: p1 and p2 are left-side ('b'), p3 and p4 are right-side ('a').
            spec4 = _mmi_spec("mode_varfdtd", "mmi_2x2")
            res4 = attach_evidence_v2(
                spec4,
                ModeVarFDTDSolverAdapter(
                    api=_make_api(status_code=2.0, four_port=True, p0_log="Auto Shutoff: 5.0e-06\n")
                ).run(spec4, work_dir=root / "var4"),
            )
            validate_result_v2(res4, spec4)
            # If p2 mistakenly read 'a' (0.95) instead of 'b' (0.02+0.01j), passivity would explode (>1.8).
            p2_out = res4["s_matrix"][0]["outputs"]["p2"]
            self.assertAlmostEqual(p2_out[0], 0.02, places=6)
            self.assertAlmostEqual(p2_out[1], 0.01, places=6)

            # Wavelength grid mismatch must raise ValueError (no silent extrapolation).
            bad_wl = np.array([[1.555e-6], [1.549e-6], [1.545e-6]])
            with self.assertRaisesRegex(ValueError, "wavelength grid mismatch"):
                ModeVarFDTDSolverAdapter(
                    api=_make_api(status_code=2.0, varfdtd_lambda=bad_wl)
                ).run(_mmi_spec("mode_varfdtd", "mmi_1x2"), work_dir=root / "bad_wl")

            # Short sample array must raise ValueError (no raw_vals[-1] padding).
            short_exp = {"p2": {"lambda": np.array([[1.545e-6], [1.555e-6]]), "a": np.array([[0.7 + 0j], [0.7 + 0j]])}}
            with self.assertRaisesRegex(ValueError, "sample count mismatch|grid mismatch"):
                ModeVarFDTDSolverAdapter(
                    api=_make_api(status_code=2.0, varfdtd_exp_override=short_exp)
                ).run(_mmi_spec("mode_varfdtd", "mmi_1x2"), work_dir=root / "short_exp")

            # Missing port must raise ValueError instead of falling back to synthetic S parameters.
            with self.assertRaisesRegex(ValueError, "Incomplete varFDTD port evidence"):
                ModeVarFDTDSolverAdapter(
                    api=_make_api(status_code=2.0, varfdtd_missing_ports=("p3",))
                ).run(_mmi_spec("mode_varfdtd", "mmi_1x2"), work_dir=root / "missing_p3")

    def test_mode_eme_grid_validation_missing_port_and_multi_candidate_group_spans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Multi-candidate mmi_length sweep updates EME group spans per candidate & discloses 'make passive'.
            StrictV261Host._eme_group_spans_seen.clear()
            spec_multi = _mmi_spec(
                "mode_eme",
                "mmi_1x2",
                solver_settings={"num_modes": 16},
                candidates=[
                    {"id": "short", "values": {"mmi_length": 30.0}},
                    {"id": "long", "values": {"mmi_length": 36.0}},
                ],
                max_trials=2,
                max_cost_units=200,
            )
            res = attach_evidence_v2(spec_multi, ModeEMESolverAdapter(api=_make_api()).run(spec_multi, work_dir=root / "eme_multi"))
            validate_result_v2(res, spec_multi)
            self.assertTrue(any("make passive" in a for a in res["model_assumptions"]))
            np.testing.assert_allclose(StrictV261Host._eme_group_spans_seen, [[4e-6, 30e-6, 4e-6], [4e-6, 36e-6, 4e-6]])

            # Wavelength grid mismatch must raise ValueError (never fall back to user s matrix).
            bad_sw = {
                "wavelength": np.array([[1.555e-6], [1.549e-6], [1.545e-6]]),
                "s11": np.array([0.01, 0.01, 0.01]),
                "s21": np.array([0.67, 0.67, 0.67]),
                "s31": np.array([0.67, 0.67, 0.67]),
            }
            with self.assertRaisesRegex(ValueError, "EME wavelength sweep grid mismatch"):
                ModeEMESolverAdapter(api=_make_api(eme_sweep=bad_sw)).run(_mmi_spec("mode_eme"), work_dir=root / "eme_bad_wl")

            # Missing s31 port must raise ValueError (never fill [0.0, 0.0]).
            missing_p3 = {
                "wavelength": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
                "s11": np.array([0.01, 0.01, 0.01]),
                "s21": np.array([0.67, 0.67, 0.67]),
            }
            with self.assertRaisesRegex(ValueError, "Incomplete EME port evidence: missing s31"):
                ModeEMESolverAdapter(api=_make_api(eme_sweep=missing_p3)).run(_mmi_spec("mode_eme"), work_dir=root / "eme_no_p3")

    def test_heat_real_log_residual_unobserved_and_al_assumption(self):
        spec = _heat_spec()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unconverged _p0.log heat_residual MUST NOT be overwritten by hardcoded 1e-7.
            r_high = attach_evidence_v2(
                spec,
                HeatSolverAdapter(api=_make_api(p0_log="heat_residual: 5.0e-2\n")).run(spec, work_dir=root / "h_high"),
            )
            self.assertAlmostEqual(r_high["solver_telemetry"]["residual"], 0.05)
            self.assertEqual(r_high["physics_status"], "physically_invalid")
            self.assertEqual(r_high["candidate_results"][0]["failed_gates"], ["solver_convergence"])

            # Missing residual in status & log MUST stay None (needs_review), never fabricated 1e-7, and disclose Al.
            r_none = attach_evidence_v2(
                spec,
                HeatSolverAdapter(api=_make_api(p0_log="Simulation completed successfully\n")).run(spec, work_dir=root / "h_none"),
            )
            self.assertIsNone(r_none["solver_telemetry"]["residual"])
            self.assertEqual(r_none["evidence_bundle"]["gates"][0]["status"], "needs_review")
            self.assertTrue(r_none["thermal_summary"]["domain_ok"])
            self.assertTrue(any("Al (Aluminium) - CRC" in a for a in r_none["model_assumptions"]))
            mat = read_thermal_mat(root / "h_none" / "artifacts" / "thermal_phase_shifter.mat")
            self.assertAlmostEqual(round(mat["max_k"], 4), r_none["thermal_summary"]["max_k"], places=4)

            # "failed to converge" in _p0.log flags diverged -> physically_invalid.
            r_fail = attach_evidence_v2(
                spec,
                HeatSolverAdapter(api=_make_api(p0_log="Warning: the heat transport solver failed to converge.\n")).run(
                    spec, work_dir=root / "h_fail"
                ),
            )
            self.assertTrue(r_fail["solver_telemetry"]["diverged"])
            self.assertEqual(r_fail["physics_status"], "physically_invalid")

    def test_interconnect_ona_order_strict_grid_and_no_synthetic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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
            sp_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            spec = _icp_spec(sp_sha)

            # Happy path: ONA without status leaves residual=None (needs_review), computes real IL.
            res = attach_evidence_v2(
                spec,
                InterconnectSolverAdapter(api=_make_api()).run(spec, work_dir=root / "icp_ok", upstream_files={"mmi": sp}),
            )
            validate_result_v2(res, spec)
            self.assertIsNone(res["solver_telemetry"]["residual"])
            self.assertEqual(res["evidence_bundle"]["gates"][0]["status"], "needs_review")
            self.assertLess(res["candidate_results"][0]["metrics_map"]["insertion_loss_db"], 2.0)

            # Wavelength grid mismatch must raise ValueError.
            bad_tr = {
                "wavelength": np.array([[1.555e-6], [1.549e-6], [1.545e-6]]),
                "TE0 transmission": np.array([0.85 + 0j, 0.85 + 0j, 0.85 + 0j]),
            }
            with self.assertRaisesRegex(ValueError, "wavelength grid mismatch"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=bad_tr)).run(spec, work_dir=root / "icp_wl", upstream_files={"mmi": sp})

            # Short transmission array must raise ValueError (never arr[-1] padding).
            short_tr = {
                "wavelength": np.array([[1.555e-6], [1.545e-6]]),
                "TE0 transmission": np.array([0.85 + 0j, 0.85 + 0j]),
            }
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=short_tr)).run(spec, work_dir=root / "icp_short", upstream_files={"mmi": sp})

            # Failed ONA transmission query must raise ValueError (never fall back to synthetic S / il_db=0.8).
            with self.assertRaisesRegex(ValueError, "Incomplete INTERCONNECT ONA transmission evidence"):
                InterconnectSolverAdapter(api=_make_api(icp_fail=True)).run(spec, work_dir=root / "icp_fail", upstream_files={"mmi": sp})


if __name__ == "__main__":
    unittest.main()

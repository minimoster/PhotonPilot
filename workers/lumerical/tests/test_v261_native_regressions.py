"""Offline regression tests locking in real Ansys Lumerical v261 (2026 R1) lumapi findings."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
from photonpilot_worker.engines.passive_common import validate_wavelength_axis
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, validate_result_v2


class StrictV261Host:
    """Offline mock enforcing real Ansys Lumerical v261 lumapi quirks (never opens commercial hosts)."""

    _disk_store: dict[str, tuple[dict[str, dict[str, object]], dict[tuple[str, str], object]]] = {}
    _eme_group_spans_seen: list[list[float]] = []
    _run_snapshots: list[dict[tuple[str, str], object]] = []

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
        if name == "EME" and prop == "group spans" and "eme_group_spans_readback" in self.cfg:
            val = self.values.get((name, prop), 0.0)
            return self.cfg["eme_group_spans_readback"](val)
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
        self._run_snapshots.append(dict(self.values))
        # Emit realistic *_p0.log during run() when configured, just like real Lumerical.
        log_text = self.cfg.get("p0_log")
        if log_text is not None and self.saved_path is not None:
            (self.saved_path.parent / f"{self.saved_path.stem}_p0.log").write_text(log_text, encoding="utf-8")

    def findmodes(self):
        return self.cfg.get("findmodes_count", 2.0)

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
                if self.cfg.get("fde_missing_neff"):
                    raise RuntimeError("missing neff")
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
        if obj.startswith("varFDTD::ports::") and dataset == "S":
            if "varfdtd_ports_s" in self.cfg:
                port = obj.split("::")[-1]
                return self.cfg["varfdtd_ports_s"][port]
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
            with self.assertRaisesRegex(ValueError, "EME wavelength sweep.*grid mismatch"):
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

    def test_fdtd_and_varfdtd_mmi_length_sweep_zero_gap_and_long_2x2_ports(self):
        # High 1: 32.5 -> 24 um same-batch sweep keeps zero gap between mmi_body and access waveguides,
        # and 128 um 2x2 MMI places all ports/sources/monitors on access waveguides outside +/-64 um.
        for engine, adapter_cls, region in (
            ("fdtd", FDTDSolverAdapter, "FDTD"),
            ("mode_varfdtd", ModeVarFDTDSolverAdapter, "varFDTD"),
        ):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                StrictV261Host._run_snapshots.clear()
                sweep_spec = _mmi_spec(
                    engine,
                    "mmi_2x2",
                    candidates=[
                        {"id": "c32", "values": {"mmi_length": 32.5}},
                        {"id": "c24", "values": {"mmi_length": 24.0}},
                    ],
                    max_trials=2,
                    max_cost_units=200,
                )
                adapter_cls(
                    api=_make_api(status_code=2.0, four_port=True, p0_log="Auto Shutoff: 5.0e-06\n")
                ).run(sweep_spec, work_dir=root / "sweep")
                self.assertEqual(len(StrictV261Host._run_snapshots), 2)
                for snap, expected_len in zip(StrictV261Host._run_snapshots, (32.5e-6, 24.0e-6)):
                    half = 0.5 * expected_len
                    self.assertAlmostEqual(float(snap[("mmi_body", "x span")]), expected_len, places=12)
                    # Access waveguides have x span = 6 um; inner edges must touch +/- half with zero air gap.
                    self.assertAlmostEqual(float(snap[("input_taper", "x")]) + 3.0e-6, -half, places=12)
                    self.assertAlmostEqual(float(snap[("input_wg_2", "x")]) + 3.0e-6, -half, places=12)
                    self.assertAlmostEqual(float(snap[("output_wg_1", "x")]) - 3.0e-6, half, places=12)
                    self.assertAlmostEqual(float(snap[("output_wg_2", "x")]) - 3.0e-6, half, places=12)
                    solver_half = 0.5 * float(snap[(region, "x span")])
                    self.assertAlmostEqual(solver_half, half + 4.0e-6, places=12)
                    if engine == "fdtd":
                        for pid in ("p1", "p2"):
                            px = float(snap[(f"FDTD::ports::{pid}", "x")])
                            self.assertLess(px, -half)
                            self.assertGreater(px, -solver_half)
                        for pid in ("p3", "p4"):
                            px = float(snap[(f"FDTD::ports::{pid}", "x")])
                            self.assertGreater(px, half)
                            self.assertLess(px, solver_half)
                    else:
                        sx = float(snap[("src_p1", "x")])
                        self.assertLess(sx, -half)
                        self.assertGreater(sx, -solver_half)
                        for pid in ("p1", "p2"):
                            mx = float(snap[(f"mon_{pid}", "x")])
                            self.assertLess(mx, -half)
                            self.assertGreater(mx, -solver_half)
                            self.assertAlmostEqual(float(snap[(f"exp_{pid}", "x")]), mx, places=12)
                        for pid in ("p3", "p4"):
                            mx = float(snap[(f"mon_{pid}", "x")])
                            self.assertGreater(mx, half)
                            self.assertLess(mx, solver_half)
                            self.assertAlmostEqual(float(snap[(f"exp_{pid}", "x")]), mx, places=12)

                # Long 128 um 2x2 MMI: ports must sit at +/-66 um (strictly outside +/-64 um multimode body).
                StrictV261Host._run_snapshots.clear()
                long_spec = _mmi_spec(
                    engine,
                    "mmi_2x2",
                    candidates=[{"id": "c128", "values": {"mmi_length": 128.0}}],
                )
                adapter_cls(
                    api=_make_api(status_code=2.0, four_port=True, p0_log="Auto Shutoff: 5.0e-06\n")
                ).run(long_spec, work_dir=root / "long128")
                snap128 = StrictV261Host._run_snapshots[-1]
                self.assertAlmostEqual(float(snap128[(region, "x span")]), 136.0e-6, places=12)
                if engine == "fdtd":
                    self.assertAlmostEqual(float(snap128[("FDTD::ports::p1", "x")]), -66.0e-6, places=12)
                    self.assertAlmostEqual(float(snap128[("FDTD::ports::p3", "x")]), 66.0e-6, places=12)
                else:
                    self.assertAlmostEqual(float(snap128[("src_p1", "x")]), -65.6e-6, places=12)
                    self.assertAlmostEqual(float(snap128[("mon_p1", "x")]), -66.3e-6, places=12)
                    self.assertAlmostEqual(float(snap128[("mon_p3", "x")]), 66.0e-6, places=12)

    def test_interconnect_no_normalization_no_fake_ports_or_metrics(self):
        # High 2: Non-passive 1.2 amplitude must NOT be normalized down or padded with fake ports/metrics.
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
            non_passive_tr = {
                "wavelength": np.array([[1.555e-6], [1.550e-6], [1.545e-6]]),
                "TE0 transmission": np.array([1.2 + 0j, 1.2 + 0j, 1.2 + 0j]),
            }
            # Without sparam export, raw unnormalized 1.2 reaches universal-gates-v2 and fails passivity.
            raw = InterconnectSolverAdapter(api=_make_api(icp_tr=non_passive_tr)).run(
                spec, work_dir=root / "icp_nonpassive_raw", upstream_files={"mmi": sp}, emit_sparam=False
            )
            self.assertEqual(len(raw["s_matrix"]), 3)
            for row in raw["s_matrix"]:
                self.assertEqual(set(row["outputs"]), {"p2"})
                self.assertAlmostEqual(row["outputs"]["p2"][0], 1.2, places=6)
            metrics = raw["candidate_results"][0]["metrics_map"]
            self.assertLess(metrics["insertion_loss_db"], -1.5)
            for fabricated in ("q_factor", "fsr_nm", "bandwidth_3db_nm", "return_loss_min_db", "crosstalk_max_db"):
                self.assertNotIn(fabricated, metrics)
            self.assertNotIn("mode_table", raw)
            with self.assertRaisesRegex(ValueError, "passive_energy_passivity"):
                attach_evidence_v2(spec, raw)

            # With default emit_sparam=True, non-passive S-matrix is also refused before writing .sparam.
            with self.assertRaisesRegex(ValueError, "Non-passive"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=non_passive_tr)).run(
                    spec, work_dir=root / "icp_nonpassive_sp", upstream_files={"mmi": sp}
                )
            self.assertFalse((root / "icp_nonpassive_sp" / "artifacts" / "interconnect_circuit.sparam").exists())

            # Requesting an unobserved metric in goals_v2 must explicitly raise ValueError.
            q_spec = deepcopy(spec)
            q_spec["goals_v2"] = [{"id": "g_q", "metric": "q_factor", "comparator": "gte", "threshold": 100.0}]
            with self.assertRaisesRegex(ValueError, "not produced by engine 'interconnect'"):
                InterconnectSolverAdapter(api=_make_api()).run(
                    q_spec, work_dir=root / "icp_missing_q", upstream_files={"mmi": sp}
                )

    def test_stale_log_permission_error_fails_closed_for_fdtd_varfdtd_and_heat(self):
        # High 3: PermissionError while cleaning stale *_p0.log must fail closed (never reuse stale 1e-6 log).
        cases = (
            ("fdtd", FDTDSolverAdapter, _mmi_spec("fdtd", "mmi_2x2"), "Auto Shutoff: 1.0e-06\n"),
            ("mode_varfdtd", ModeVarFDTDSolverAdapter, _mmi_spec("mode_varfdtd", "mmi_1x2"), "Auto Shutoff: 1.0e-06\n"),
            ("heat", HeatSolverAdapter, _heat_spec(), "heat_residual: 1e-7\n"),
        )
        for name, adapter_cls, spec, stale_text in cases:
            with self.subTest(engine=name), tempfile.TemporaryDirectory() as tmp:
                wdir = Path(tmp) / name
                # First run creates trial project + _p0.log under wdir/trials/.
                adapter_cls(api=_make_api(status_code=2.0, p0_log=stale_text)).run(spec, work_dir=wdir)
                trial_logs = list((wdir / "trials").glob("*_p0.log"))
                self.assertEqual(len(trial_logs), 1)
                # Remove checkpoint so a fresh rerun executes against the same trial project with a locked _p0.log.
                for ckpt in (wdir / "checkpoints").glob("*.json"):
                    ckpt.unlink()
                real_unlink = Path.unlink

                def locked_unlink(self_path: Path, *args, **kwargs):
                    if self_path.name.endswith("_p0.log"):
                        raise PermissionError(f"locked: {self_path}")
                    return real_unlink(self_path, *args, **kwargs)

                with patch.object(Path, "unlink", locked_unlink):
                    with self.assertRaises(PermissionError):
                        adapter_cls(api=_make_api(status_code=2.0, p0_log=None)).run(spec, work_dir=wdir)

    def test_fdtd_and_varfdtd_non_builtin_scalars_fractional_and_status_exception(self):
        # High 4: NumPy scalar / nested array status=3 must fail convergence; fractional 2.5 & status errors must fail closed.
        for engine, adapter_cls, builder in (
            ("fdtd", FDTDSolverAdapter, "mmi_2x2"),
            ("mode_varfdtd", ModeVarFDTDSolverAdapter, "mmi_1x2"),
        ):
            spec = _mmi_spec(engine, builder)
            low_log = "Auto Shutoff: 1.0e-06\n"
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for tag, bad_div in (("np_int64", np.int64(3)), ("nested_list", [[3.0]]), ("nested_ndarray", np.array([[3.0]]))):
                    res = attach_evidence_v2(
                        spec,
                        adapter_cls(api=_make_api(status_code=bad_div, p0_log=low_log)).run(spec, work_dir=root / tag),
                    )
                    self.assertTrue(res["solver_telemetry"]["diverged"])
                    self.assertEqual(res["physics_status"], "physically_invalid")
                    self.assertEqual(res["candidate_results"][0]["failed_gates"], ["solver_convergence"])

                for tag, invalid_st in (("frac_2p5", 2.5), ("np_frac", np.float64(2.5)), ("unknown_9", 9), ("bool_true", True)):
                    with self.assertRaises(ValueError):
                        adapter_cls(api=_make_api(status_code=invalid_st, p0_log=low_log)).run(spec, work_dir=root / tag)

                with self.assertRaisesRegex(ValueError, "failed to read solver status"):
                    adapter_cls(api=_make_api(status_exc="status read boom", p0_log=low_log)).run(spec, work_dir=root / "st_exc")

    def test_multipoint_missing_wavelength_axis_rejected_across_eme_varfdtd_and_icp(self):
        # High 5: Multi-point requests without a verified wavelength axis must fail closed across EME, varFDTD, INTERCONNECT.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1) EME host without emesweep/getemesweep returning bare 2D user s matrix.
            class Bare2DEmeHost(StrictV261Host):
                emesweep = None
                getemesweep = None

            bare_api = SimpleNamespace(MODE=lambda hide=True: Bare2DEmeHost("MODE", hide=hide))
            with self.assertRaisesRegex(ValueError, "wavelength"):
                ModeEMESolverAdapter(api=bare_api).run(_mmi_spec("mode_eme"), work_dir=root / "eme_multi_no_axis")

            # Verified single-point EME request with bare 2D user s matrix is still allowed.
            single_eme = _mmi_spec("mode_eme", wavelength_nm={"start": 1550.0, "stop": 1550.0, "points": 1})
            res_single = attach_evidence_v2(
                single_eme,
                ModeEMESolverAdapter(api=bare_api).run(single_eme, work_dir=root / "eme_single_2d"),
            )
            self.assertEqual(len(res_single["s_matrix"]), 1)

            # 2) varFDTD ports::<p> S dataset without wavelength axis for multi-point request.
            no_axis_ports = {
                "p1": {"S": [0.01 + 0j, 0.01 + 0j, 0.01 + 0j]},
                "p2": {"S": [0.68 + 0j, 0.68 + 0j, 0.68 + 0j]},
                "p3": {"S": [0.68 + 0j, 0.68 + 0j, 0.68 + 0j]},
            }
            with self.assertRaisesRegex(ValueError, "missing wavelength axis"):
                ModeVarFDTDSolverAdapter(
                    api=_make_api(status_code=2.0, varfdtd_ports_s=no_axis_ports)
                ).run(_mmi_spec("mode_varfdtd", "mmi_1x2"), work_dir=root / "var_no_axis")

            # 3) INTERCONNECT ONA dataset without wavelength axis for multi-point request.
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
            no_axis_tr = {"TE0 transmission": np.array([0.85 + 0j, 0.86 + 0j, 0.87 + 0j])}
            with self.assertRaisesRegex(ValueError, "missing wavelength axis"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=no_axis_tr)).run(
                    _icp_spec(sp_sha), work_dir=root / "icp_no_axis", upstream_files={"mmi": sp}
                )

    def test_native_fde_zero_modes_and_unobserved_fde_eme_residuals(self):
        # High 6: FDE findmodes()==0 or missing neff must raise (no placeholder neff=2.4);
        # unobserved FDE/EME residuals must remain None (needs_review), never hardcoded 1e-7/1e-6 + converged.
        fde_spec = {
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
            with self.assertRaisesRegex(ValueError, "found 0 modes"):
                ModeFDESolverAdapter(api=_make_api(findmodes_count=0)).run(fde_spec, work_dir=root / "fde_zero")

            with self.assertRaisesRegex(ValueError, "missing fundamental mode neff"):
                ModeFDESolverAdapter(api=_make_api(fde_missing_neff=True)).run(fde_spec, work_dir=root / "fde_no_neff")

            fde_res = attach_evidence_v2(
                fde_spec,
                ModeFDESolverAdapter(api=_make_api()).run(fde_spec, work_dir=root / "fde_unobs_res"),
            )
            self.assertIsNone(fde_res["solver_telemetry"]["residual"])
            self.assertEqual(fde_res["solver_telemetry"]["status"], "not_converged")
            self.assertEqual(fde_res["evidence_bundle"]["gates"][0]["status"], "needs_review")

            eme_spec = _mmi_spec("mode_eme")
            eme_res = attach_evidence_v2(
                eme_spec,
                ModeEMESolverAdapter(api=_make_api()).run(eme_spec, work_dir=root / "eme_unobs_res"),
            )
            self.assertIsNone(eme_res["solver_telemetry"]["residual"])
            self.assertEqual(eme_res["solver_telemetry"]["status"], "not_converged")
            self.assertEqual(eme_res["evidence_bundle"]["gates"][0]["status"], "needs_review")

    def test_mzi_calibration_requires_complete_outputs(self):
        from benchmarks.photonbench_mini.l2_reference import offline_run, measurements

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = _icp_spec("")
            spec.update(execution_mode="demo", solver_backend="l0_analytic", fidelity_tier="L0_analytic", max_cost_units=1)
            spec["wavelength_nm"].update(start=1530, stop=1570, points=9)
            del spec["upstream_artifacts"]
            dc = dict(spec, engine="fdtd", device_pack="directional_coupler",
                      project_source=dict(spec["project_source"], builder_id="dc"),
                      parameters=[dict(name="gap", target_object="coupler_region", property="gap", unit="nm", bounds=[80, 800])],
                      candidates=[dict(id="dc0", values=dict(gap=320))],
                      goals_v2=[dict(id="il", metric="IL_max_db", comparator="lte", threshold=20)],
                      port_mappings=[dict(port_id=k, monitor_object=k, result_dataset="S", mode_index=1)
                                     for k in ("p1", "p3", "p2", "p4")])
            from photonpilot_worker.solvers import select
            select(dc).run(dc, work_dir=root)
            sp = root / "artifacts/directional_coupler.sparam"
            spec["wavelength_nm"].update(start=1545, stop=1555, points=3)
            for files in ({}, {"mmi": sp}):
                if files:
                    spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi",
                                                       sha256=hashlib.sha256(sp.read_bytes()).hexdigest())]
                clean = offline_run(spec, upstream_files=files)
                values, _ = measurements(clean, "L0_analytic", upstream_files=files)
                self.assertAlmostEqual(values["c0", "nominal"]["insertion_loss_db"], 0.898062 if files else 120, places=6)
                if not files:
                    # Both outputs can be dark locally if transmission exists outside the band.
                    band = deepcopy(spec)
                    band["goals_v2"][0]["band_nm"] = [1549, 1551]
                    local = offline_run(band)
                    local["result"]["s_matrix"][1]["outputs"]["p4"] = [0, 0]
                    attach_evidence_v2(band, local["result"])
                    checked, _ = measurements(local, "L0_analytic")
                    self.assertEqual(checked["c0", "nominal"]["insertion_loss_db"], 120)
                for bad in ("missing", "extra", "middle", "zero"):
                    with self.subTest(bad=bad, asset=bool(files)):
                        record = deepcopy(clean)
                        for j, sample in enumerate(record["result"]["s_matrix"]):
                            out = sample["outputs"]
                            if bad == "missing":
                                del out["p4"]
                            elif bad == "extra":
                                out["aux"] = [0, 0]
                            elif bad == "middle" and j == 1:
                                out["aux"] = out.pop("p4")
                            elif bad == "zero":
                                out["p3"] = out["p4"] = [0, 0]
                        attach_evidence_v2(spec, record["result"])
                        with self.assertRaises(ValueError):
                            measurements(record, "L0_analytic", upstream_files=files)


    def test_mzi_named_coupler_and_calibration(self):
        from benchmarks.photonbench_mini.l2_reference import offline_run, measurements
        from photonpilot_worker.solvers import select

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for names in (("p1", "p2", "p3", "p4"), ("in", "bar", "cross", "aux"), ("p1", "p2", "p3", "aux")):
                with self.subTest(names=names):
                    sp = root / "dc.sparam"
                    outputs = dict(zip(names, ([0.02, 0], [0.76, 0], [0, -0.60], [0.001, 0])))
                    write_sparam(sp, [
                        dict(candidate_id="c0", corner_id="nominal", wavelength_nm=wl, port_in=names[0], outputs=outputs)
                        for wl in (1545, 1547.5, 1550, 1552.5, 1555)
                    ], ports=list(names))
                    spec = _icp_spec(hashlib.sha256(sp.read_bytes()).hexdigest())
                    files = {"mmi": sp}
                    if names[0] == "p1" and names[-1] == "aux":
                        tr = {"wavelength_nm": [1545, 1550, 1555], "TE0 transmission": [0.89j] * 3}
                        r = InterconnectSolverAdapter(api=_make_api(icp_tr=tr)).run(spec, work_dir=root / "ona", upstream_files=files)
                        self.assertAlmostEqual(r["candidate_results"][0]["metrics_map"]["insertion_loss_db"], 1.0122, places=6)
                        continue
                    spec.update(execution_mode="demo", solver_backend="l0_analytic", fidelity_tier="L0_analytic", max_cost_units=1)
                    spec["wavelength_nm"]["points"] = 5
                    if names[0] == "in":
                        spec["device_pack"] = spec["project_source"]["builder_id"] = "mzi_interferometer"
                        spec["parameters"] = [dict(name="arm_length", target_object="mzi_arms", property="x span", unit="um", bounds=[10, 5000])]
                        spec["candidates"][0]["values"] = {"arm_length": 200}
                        r = select(spec).run(spec, upstream_files=files)
                        self.assertAlmostEqual(r["candidate_results"][0]["metrics_map"]["insertion_loss_db"], 13.278822, places=6)
                        continue
                    for port, expected in (("p3", 13.278822179), ("p4", 0.832103233)):
                        if port == "p4":
                            spec["goals_v2"][0].update(port_in="p1", port_out=port)
                        record = offline_run(spec, upstream_files=files)
                        self.assertEqual(record["pairing_contract"]["signal_ports"], [port])
                        measured, _ = measurements(record, "L0_analytic", upstream_files=files)
                        self.assertAlmostEqual(measured["c0", "nominal"]["insertion_loss_db"], expected, places=8)
                        self.assertEqual(record["result"]["candidate_results"][0]["numeric_passes"], port == "p4")

    def test_mzi_ona_mapped_channel(self):
        from benchmarks.photonbench_mini.l2_reference import build_pairing_contract, measurements, L2

        for port in ("p2", "p3"):
            with tempfile.TemporaryDirectory() as tmp:
                spec = _icp_spec("")
                del spec["upstream_artifacts"]
                spec["port_mappings"] = [dict(port_id=k, monitor_object=k, result_dataset="S", mode_index=1) for k in ("p1", port)]
                spec["goals_v2"][0].update(port_in="p1", port_out=port)
                tr = {"wavelength_nm": [1545, 1550, 1555], "TE0 transmission": [0.9j] * 3}
                r = InterconnectSolverAdapter(api=_make_api(icp_tr=tr)).run(spec, work_dir=Path(tmp))
                record = dict(spec=spec, result=attach_evidence_v2(spec, r), elapsed_s=0.1, mock_session=True)
                measured, _ = measurements(record, L2)
                self.assertAlmostEqual(measured["c0", "nominal"]["insertion_loss_db"], 0.915150, places=6)
                spec["goals_v2"][0]["port_out"] = "p3" if port == "p2" else "p2"
                with self.assertRaises(ValueError):
                    build_pairing_contract(spec, r)


    def test_builtin_ona_band_uses_observed_channel(self):
        spec = _icp_spec("")
        del spec["upstream_artifacts"]
        grid = [1545, 1547.5, 1550, 1552.5, 1555]
        spec["wavelength_nm"]["points"] = len(grid)
        tr = {"wavelength_nm": grid, "TE0 transmission": [0.1j, 0.9j, 0.95j, 0.1j, 0.1j]}
        for ports in ({}, {"port_in": "p1", "port_out": "p2"}):
            with tempfile.TemporaryDirectory() as tmp:
                spec["goals_v2"] = [
                    dict(id=m, metric=m, band_nm=[1547, 1551], comparator=cmp, threshold=1, **ports)
                    for m, cmp in (("insertion_loss_db", "lte"), ("extinction_ratio_db", "gte"))
                ]
                result = InterconnectSolverAdapter(api=_make_api(icp_tr=tr)).run(spec, work_dir=Path(tmp))
                metrics = result["candidate_results"][0]["metrics_map"]
                self.assertAlmostEqual(metrics["insertion_loss_db"], 0.915150, places=6)
                self.assertAlmostEqual(metrics["extinction_ratio_db"], 0.469622, places=6)

    def test_interconnect_scoped_port_and_band_goals(self):
        # ONA observes only p2 with 0.95 / 0.1 / 0.1 across 1545 / 1550 / 1555 nm.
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
            ona_tr = {
                "wavelength_nm": [1545.0, 1550.0, 1555.0],
                "TE0 transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
            }

            # Targeting unobserved output port p3 must raise ValueError.
            p3_spec = _icp_spec(sp_sha)
            p3_spec["goals_v2"] = [{"id": "il_p3", "metric": "insertion_loss_db", "port_out": "p3", "comparator": "lte", "threshold": 4.0}]
            with self.assertRaisesRegex(ValueError, "unobserved output port 'p3'"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                    p3_spec, work_dir=root / "icp_p3", upstream_files={"mmi": sp}
                )

            # Targeting unobserved input port p2 must raise ValueError.
            in_spec = _icp_spec(sp_sha)
            in_spec["goals_v2"] = [{"id": "il_in", "metric": "insertion_loss_db", "port_in": "p2", "comparator": "lte", "threshold": 4.0}]
            with self.assertRaisesRegex(ValueError, "unobserved input port 'p2'"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                    in_spec, work_dir=root / "icp_in", upstream_files={"mmi": sp}
                )

            # Band [1550, 1555] nm has amplitudes [0.1, 0.1] -> 20.0 dB IL, must FAIL <= 4.0 dB (not use out-of-band 1545 nm 0.95).
            for metric in ("insertion_loss_db", "IL_max_db"):
                band_spec = _icp_spec(sp_sha)
                band_spec["goals_v2"] = [
                    {"id": "il_band", "metric": metric, "band_nm": [1550.0, 1555.0], "comparator": "lte", "threshold": 4.0}
                ]
                res = attach_evidence_v2(
                    band_spec,
                    InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                        band_spec, work_dir=root / f"icp_band_{metric}", upstream_files={"mmi": sp}
                    ),
                )
                validate_result_v2(res, band_spec)
                row = res["candidate_results"][0]
                self.assertAlmostEqual(row["metrics_map"][metric], 20.0, places=6)
                self.assertFalse(row["goal_verdicts"]["il_band"])
                self.assertFalse(row["numeric_passes"])

            # Empty band or unsupported scalar-metric band scoping must be rejected explicitly.
            empty_band = _icp_spec(sp_sha)
            empty_band["goals_v2"] = [{"id": "g_empty", "metric": "IL_max_db", "band_nm": [1560.0, 1570.0], "comparator": "lte", "threshold": 4.0}]
            with self.assertRaisesRegex(ValueError, "no observed wavelength samples"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                    empty_band, work_dir=root / "icp_empty_band", upstream_files={"mmi": sp}
                )

            bad_metric_band = _icp_spec(sp_sha)
            bad_metric_band["goals_v2"] = [{"id": "g_q", "metric": "q_factor", "band_nm": [1550.0, 1555.0], "comparator": "gte", "threshold": 100.0}]
            with self.assertRaisesRegex(ValueError, "not supported"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                    bad_metric_band, work_dir=root / "icp_q_band", upstream_files={"mmi": sp}
                )

    def test_contradictory_wavelength_and_frequency_axes_rejected(self):
        grid = [1545.0, 1550.0, 1555.0]
        c_m_s = 299792458.0
        # Ascending wavelength_nm + descending wavelength must raise ValueError instead of silently overwriting order.
        contradictory = {
            "wavelength_nm": [1545.0, 1550.0, 1555.0],
            "wavelength": [1.555e-6, 1.550e-6, 1.545e-6],
            "TE0 transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
        }
        with self.assertRaisesRegex(ValueError, "contradictory wavelength axes"):
            validate_wavelength_axis(contradictory, grid, "test", require_axis=True)

        # Reversed frequency axis f against ascending lambda must also be rejected.
        contradictory_f = {
            "lambda": [1.545e-6, 1.550e-6, 1.555e-6],
            "f": [c_m_s / 1.555e-6, c_m_s / 1.550e-6, c_m_s / 1.545e-6],
            "S": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
        }
        with self.assertRaisesRegex(ValueError, "contradictory wavelength axes"):
            _port_samples(contradictory_f, "S", grid, "p2")

        # Consistent descending lambda + matching frequency axis f must succeed and sort ascending.
        consistent = {
            "lambda": [1.555e-6, 1.550e-6, 1.545e-6],
            "f": [c_m_s / 1.555e-6, c_m_s / 1.550e-6, c_m_s / 1.545e-6],
        }
        self.assertEqual(validate_wavelength_axis(consistent, grid, "test", require_axis=True), [2, 1, 0])

        # End-to-end INTERCONNECT ONA rejects contradictory axes rather than flipping 0.95 <-> 0.1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sp = root / "mmi.sparam"
            write_sparam(
                sp,
                [
                    {"candidate_id": "c0", "corner_id": "nominal", "wavelength_nm": wl, "port_in": "p1",
                     "outputs": {"p1": [0.01, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]}}
                    for wl in grid
                ],
                ports=["p1", "p2", "p3"],
            )
            sp_sha = hashlib.sha256(sp.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "contradictory wavelength axes"):
                InterconnectSolverAdapter(api=_make_api(icp_tr=contradictory)).run(
                    _icp_spec(sp_sha), work_dir=root / "icp_contra", upstream_files={"mmi": sp}
                )

    def test_eme_group_spans_readback_vector_shapes(self):
        spec = _mmi_spec("mode_eme", "mmi_1x2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # (3,), (1, 3), and (3, 1) singleton-axis 2D vectors must all pass readback without TypeError.
            for tag, shape_fn in (
                ("1d_3", lambda v: np.asarray(v, dtype=float).reshape(3)),
                ("2d_1x3", lambda v: np.asarray(v, dtype=float).reshape(1, 3)),
                ("2d_3x1", lambda v: np.asarray(v, dtype=float).reshape(3, 1)),
            ):
                with self.subTest(shape=tag):
                    res = ModeEMESolverAdapter(api=_make_api(eme_group_spans_readback=shape_fn)).run(
                        spec, work_dir=root / f"eme_{tag}"
                    )
                    self.assertEqual(len(res["s_matrix"]), 3)

            # True 2D matrix (2, 3) and mismatched values must be rejected with ValueError.
            for tag, bad_fn in (
                ("2d_2x3", lambda v: np.vstack([v, v])),
                ("bad_val", lambda v: np.asarray([[4e-6, 99e-6, 4e-6]])),
            ):
                with self.subTest(bad=tag), self.assertRaisesRegex(ValueError, "Parameter readback mismatch for EME group spans"):
                    ModeEMESolverAdapter(api=_make_api(eme_group_spans_readback=bad_fn)).run(
                        spec, work_dir=root / f"eme_{tag}"
                    )

    def test_interconnect_l2_reference_worst_case_il_parity_and_tamper_rejection(self):
        from benchmarks.photonbench_mini.l2_reference import L1, L2, OFFLINE, compare, measurements, offline_run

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
            ona_tr = {
                "wavelength_nm": [1545.0, 1550.0, 1555.0],
                "TE0 transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
            }

            for tag, band in (("unscoped", None), ("band_1550_1555", [1550.0, 1555.0])):
                with self.subTest(case=tag):
                    spec = _icp_spec(sp_sha)
                    goal = {"id": "g1", "metric": "insertion_loss_db", "comparator": "lte", "threshold": 4.0}
                    if band is not None:
                        goal["band_nm"] = band
                    spec["goals_v2"] = [goal]

                    raw_res = InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                        spec, work_dir=root / f"l2_{tag}", upstream_files={"mmi": sp}
                    )
                    res = attach_evidence_v2(spec, raw_res)
                    ref = dict(mock_session=True, spec=spec, result=res, elapsed_s=0.5)

                    # l2_reference independently recomputes worst-case IL = 20.0 dB and accepts the honest record.
                    vals, _info = measurements(ref, L2)
                    self.assertAlmostEqual(vals[("c0", "nominal")]["insertion_loss_db"], 20.0, places=6)

                    # Paired L1-vs-L2 calibration succeeds cleanly for both unscoped and sub-band specs.
                    l1_spec = deepcopy(spec)
                    l1_spec.update(execution_mode="demo", fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
                    proxy = offline_run(l1_spec, work_dir=root / f"l1_{tag}", upstream_files={"mmi": sp})
                    pair = compare(proxy, ref, OFFLINE)
                    il_row = next(e for e in pair["errors"] if e["metric"] == "insertion_loss_db")
                    self.assertAlmostEqual(il_row["reference"], 20.0, places=6)

                    # Tampering summary IL to out-of-band peak 0.445528 dB (even re-signed) MUST be rejected!
                    tampered = deepcopy(ref)
                    tampered["result"]["candidate_results"][0]["metrics_map"]["insertion_loss_db"] = 0.445528
                    tampered["result"]["candidate_results"][0]["goal_verdicts"]["g1"] = True
                    tampered["result"]["candidate_results"][0]["numeric_passes"] = True
                    attach_evidence_v2(spec, tampered["result"])
                    with self.assertRaisesRegex(ValueError, "insertion_loss_db inconsistent with raw evidence"):
                        measurements(tampered, L2)


if __name__ == "__main__":
    unittest.main()

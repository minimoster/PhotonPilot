import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator
from photonpilot_worker import execute
from photonpilot_worker.device_packs.surrogates import evaluate_surrogate
from photonpilot_worker.engines.heat_solver import HeatSolverAdapter
from photonpilot_worker.engines.mode_fde_solver import ModeFDESolverAdapter
from photonpilot_worker.engines.thermal_map import REQUIRED_COORDINATE_SYSTEM, write_thermal_mat
from photonpilot_worker.guardrails import (
    CATALOG,
    LIMITS,
    contract,
    diagnosis,
    preflight_guardrails,
    resolve_stack,
)
from photonpilot_worker.mcp_server import dispatch

ROOT = Path(__file__).resolve().parents[3]
CASES = json.loads((ROOT / "benchmarks/photonbench_mini/class_c.json").read_text())


class Guardrails(unittest.TestCase):
    def test_class_c(self):
        from benchmarks.photonbench_mini.class_c import run
        for name, task in run()["tasks"].items():
            self.assertTrue(task["passed"], name)

    def test_contract(self):
        validator = Draft202012Validator(contract("pdk-guardrails.v1.schema.json"))
        validator.validate(CATALOG)
        # M1: Catalog schema supports adding a third stack and extra aliases without fixed maxItems.
        extended = deepcopy(CATALOG)
        extended["stacks"]["lnoi_300nm"] = dict(
            CATALOG["stacks"]["sin_400nm"],
            stack_id="lnoi_300nm",
            core_material="LiNbO3 (Thin Film)",
            core_thickness_nm=300.0,
            n_core_1550=2.21,
            dn_dt=3.3e-5,
            ng_core_1550=2.28,
            etch_nm=150.0,
        )
        extended["loss_db"].append("extra_loss_db")
        validator.validate(extended)

        self.assertEqual(contract("experiment.v2.schema.json")["properties"]["project_source"]
                         ["properties"]["pdk"], validator.schema["oneOf"][1])
        spec = deepcopy(CASES["pml"])
        del spec["solver_settings"]
        source = spec["project_source"]
        source["pdk"] = dict(LIMITS, min_width_nm=450)
        validator.validate(source["pdk"])
        self.assertEqual(dispatch("preflight_guardrails", {"spec": spec}, None)["status"], "ok")
        for width in [550, 10]:
            source["pdk"]["min_width_nm"] = width
            self.assertEqual(preflight_guardrails(spec)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
        for invalid in [{}, dict(LIMITS, unknown=2), dict(LIMITS, min_ppw=True)]:
            source["pdk"] = invalid
            self.assertFalse(validator.is_valid(invalid))
            self.assertEqual(preflight_guardrails(spec)["diagnostic"]["code"], "SCHEMA_ERROR")

    def test_unit_conversion_and_incompatible_units(self):
        strip = deepcopy(CASES["pml"])
        del strip["solver_settings"]
        strip["parameters"] = [{"name": "width", "target_object": "core", "property": "x span", "unit": "um"}]
        strip["candidates"] = [{"id": "a", "values": {"width": 50}}]
        self.assertEqual(preflight_guardrails(strip)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
        strip["candidates"][0]["values"]["width"] = 0.5
        self.assertEqual(preflight_guardrails(strip)["status"], "ok")
        strip["parameters"][0]["unit"] = "W"
        self.assertEqual(preflight_guardrails(strip)["diagnostic"]["code"], "SCHEMA_ERROR")

        mmi = deepcopy(CASES["pml"])
        del mmi["solver_settings"]
        mmi["device_pack"] = "mmi_splitter"
        mmi["project_source"]["builder_id"] = "mmi_splitter"
        mmi["parameters"] = [{"name": "mmi_length", "target_object": "mmi", "property": "x span", "unit": "µm"}]
        mmi["candidates"] = [{"id": "a", "values": {"mmi_length": 999999}}]
        self.assertEqual(preflight_guardrails(mmi)["diagnostic"]["code"], "GUARDRAIL_REJECTED")

        heat = deepcopy(CASES["pml"])
        del heat["solver_settings"]
        heat["engine"] = "heat"
        heat["device_pack"] = "thermal_phase_shifter"
        heat["project_source"]["builder_id"] = "tin_top_heater"
        heat["parameters"] = [{"name": "heater_power_mw", "target_object": "heater", "property": "power", "unit": "W"}]
        heat["candidates"] = [{"id": "a", "values": {"heater_power_mw": 1000}}]
        self.assertEqual(preflight_guardrails(heat)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
        heat["candidates"][0]["values"]["heater_power_mw"] = 0.05
        self.assertEqual(preflight_guardrails(heat)["status"], "ok")
        heat["parameters"][0]["unit"] = "nm"
        self.assertEqual(preflight_guardrails(heat)["diagnostic"]["code"], "SCHEMA_ERROR")

    def test_custom_stack_and_m3_drifts(self):
        # M1: Constrained custom PDK stack takes effect at preflight and surrogate runtime.
        custom = deepcopy(CASES["pml"])
        del custom["solver_settings"]
        custom["project_source"]["stack_id"] = "custom"
        custom["project_source"]["pdk"] = dict(
            LIMITS,
            stack=dict(
                stack_id="lnoi_300nm",
                core_material="LiNbO3",
                clad_material="SiO2",
                core_thickness_nm=300.0,
                n_core_1550=2.21,
                n_clad_1550=1.444,
                dn_dt=3.3e-5,
                etch_nm=150.0,
            ),
        )
        custom["goals_v2"] = [{"id": "idx", "metric": "neff", "comparator": "gte", "threshold": 2.0}]
        self.assertEqual(preflight_guardrails(custom)["status"], "ok")
        surrogate = evaluate_surrogate(custom, {"width": 500.0}, [1550.0])
        self.assertLess(surrogate["fde_metrics"]["neff"], 2.21)

        custom["goals_v2"][0]["threshold"] = 2.5
        self.assertEqual(preflight_guardrails(custom)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
        custom["goals_v2"][0]["threshold"] = 2.0
        custom["project_source"]["pdk"]["stack"]["n_core_1550"] = 1.4
        self.assertEqual(preflight_guardrails(custom)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
        custom["project_source"]["pdk"]["stack"]["n_core_1550"] = 2.21
        custom["project_source"]["stack_id"] = "soi_220nm"
        self.assertEqual(preflight_guardrails(custom)["diagnostic"]["code"], "SCHEMA_ERROR")

        # M3(a): Guardrail violation takes precedence over parameter bounds.
        both = deepcopy(CASES["pml"])
        del both["solver_settings"]
        both["parameters"][0]["bounds"] = [400, 600]
        both["candidates"][0]["values"]["width"] = 700
        both["goals_v2"] = [{"id": "idx", "metric": "neff", "comparator": "gte", "threshold": 5}]
        self.assertEqual(preflight_guardrails(both)["diagnostic"]["code"], "GUARDRAIL_REJECTED")

        # M3(c): Native MMI loss_db metrics reject negative loss goals.
        for metric in ("modal_IL_max_db", "native_T_EL_max_db"):
            neg = deepcopy(CASES["pml"])
            del neg["solver_settings"]
            neg["goals_v2"] = [{"id": "mmi", "metric": metric, "comparator": "lte", "threshold": -0.1}]
            self.assertEqual(preflight_guardrails(neg)["diagnostic"]["code"], "GUARDRAIL_REJECTED")

    def test_devin_audit_h1_aliases_h3_l1_stack_and_m1_merged_stack(self):
        # H1: Solver-recognized aliases (w, wg_width) cannot bypass guardrails.
        for alias in ("w", "wg_width"):
            a = deepcopy(CASES["pml"])
            del a["solver_settings"]
            a["parameters"] = [{"name": alias, "target_object": "core", "property": "x span", "unit": "nm"}]
            a["candidates"] = [{"id": "a", "values": {alias: 10}}]
            self.assertEqual(preflight_guardrails(a)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
            a["parameters"][0]["unit"] = "W"
            self.assertEqual(preflight_guardrails(a)["diagnostic"]["code"], "SCHEMA_ERROR")

        # H3: L1_fast_physics deterministically rejected on sin_400nm and custom stacks.
        for stack_id in ("sin_400nm", "custom"):
            l1 = deepcopy(CASES["pml"])
            del l1["solver_settings"]
            l1["fidelity_tier"] = "L1_fast_physics"
            l1["max_cost_units"] = 10
            l1["project_source"]["stack_id"] = stack_id
            resp = preflight_guardrails(l1)
            self.assertEqual(resp["diagnostic"]["code"], "GUARDRAIL_REJECTED")
            self.assertFalse(resp["diagnostic"]["retryable"])
            self.assertEqual(resp["diagnostic"]["recommended_action"], "reject_and_replan")
            with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                evaluate_surrogate(l1, {"width": 500.0}, [1550.0], use_l1_scipy=True)

        l1_soi = deepcopy(CASES["pml"])
        del l1_soi["solver_settings"]
        l1_soi["fidelity_tier"] = "L1_fast_physics"
        l1_soi["max_cost_units"] = 10
        l1_soi["project_source"]["stack_id"] = "soi_220nm"
        self.assertEqual(preflight_guardrails(l1_soi)["status"], "ok")

        # M1: Thin custom stack omitting etch/slab derives slab=0, etch=100; whitespace-only core_material fails SCHEMA_ERROR.
        thin = deepcopy(CASES["pml"])
        del thin["solver_settings"]
        thin["project_source"]["stack_id"] = "custom"
        thin["project_source"]["pdk"] = dict(
            LIMITS,
            stack=dict(
                core_material="SiN-thin",
                clad_material="SiO2",
                core_thickness_nm=100.0,
                n_core_1550=2.0,
                n_clad_1550=1.444,
                dn_dt=2.45e-5,
            ),
        )
        self.assertEqual(preflight_guardrails(thin)["status"], "ok")
        merged = resolve_stack(thin)
        self.assertEqual(merged["etch_nm"], 100.0)
        self.assertEqual(merged["slab_thickness_nm"], 0.0)
        thin["project_source"]["pdk"]["stack"]["core_material"] = "   "
        self.assertEqual(preflight_guardrails(thin)["diagnostic"]["code"], "SCHEMA_ERROR")

    def test_devin_audit_h2_execution_unit_equivalence_and_immutability(self):
        # H2 optical L1: 500 nm == 0.5 um == 0.5 µm == 5e-7 m produce identical neff without mutating spec.
        neffs = []
        for unit, val in (("nm", 500.0), ("um", 0.5), ("µm", 0.5), ("m", 5e-7)):
            spec = deepcopy(CASES["pml"])
            del spec["solver_settings"]
            spec["fidelity_tier"] = "L1_fast_physics"
            spec["max_cost_units"] = 10
            spec["parameters"] = [{"name": "width", "target_object": "core", "property": "x span", "unit": unit}]
            spec["candidates"] = [{"id": "a", "values": {"width": val}}]
            before = deepcopy(spec)
            self.assertEqual(preflight_guardrails(spec)["status"], "ok")
            res = ModeFDESolverAdapter(spec).run(spec)
            self.assertEqual(spec, before)
            neffs.append(res["candidate_results"][0]["metrics_map"]["neff"])
        for other in neffs[1:]:
            self.assertAlmostEqual(neffs[0], other, places=10)

        # H2 HEAT: 50 mW == 0.05 W produce identical peak temperature without mutating spec.
        max_temps = []
        with tempfile.TemporaryDirectory() as folder:
            for unit, val in (("mW", 50.0), ("W", 0.05)):
                hspec = {
                    "version": "2.0",
                    "template": "universal-lumerical-v2",
                    "engine": "heat",
                    "device_pack": "thermal_phase_shifter",
                    "execution_mode": "demo",
                    "max_trials": 1,
                    "project_source": {
                        "mode": "parameterized_builder",
                        "builder_id": "tin_top_heater",
                        "stack_id": "soi_220nm",
                    },
                    "parameters": [{"name": "heater_power_mw", "target_object": "heater", "property": "power", "unit": unit}],
                    "candidates": [{"id": "a", "values": {"heater_power_mw": val}}],
                    "corners": [{"id": "nominal", "offsets": {}}],
                    "goals_v2": [{"id": "p_pi", "metric": "p_pi_mw", "comparator": "lte", "threshold": 100.0}],
                }
                before = deepcopy(hspec)
                self.assertEqual(preflight_guardrails(hspec)["status"], "ok")
                hres = HeatSolverAdapter(hspec).run(hspec, work_dir=Path(folder))
                self.assertEqual(hspec, before)
                max_temps.append(hres["thermal_summary"]["max_k"])
        self.assertAlmostEqual(max_temps[0], max_temps[1], places=10)

    def test_uploaded_asset_native_mapping_preserves_approved_unit_and_rejects_unapproved(self):
        import os
        from contextlib import contextmanager
        from photonpilot_worker.engines import runner

        base_spec = {
            "version": "2.0",
            "template": "universal-lumerical-v2",
            "engine": "mode_fde",
            "device_pack": "strip_waveguide",
            "execution_mode": "lumerical",
            "max_trials": 1,
            "source_asset_id": "asset_fde_1",
            "project_source": {
                "mode": "uploaded_asset",
                "asset_id": "asset_fde_1",
                "stack_id": "soi_220nm",
            },
            "wavelength_nm": {"start": 1500.0, "stop": 1600.0, "points": 3},
            "parameters": [{"name": "width", "target_object": "core", "property": "x span", "unit": "um"}],
            "candidates": [{"id": "a", "values": {"width": 0.5}}],
            "corners": [{"id": "nominal", "offsets": {}}],
            "goals_v2": [{"id": "idx", "metric": "neff", "comparator": "gte", "threshold": 2.0}],
        }
        self.assertEqual(preflight_guardrails(base_spec)["status"], "ok")

        setnamed_calls = []

        class StubApp:
            def __init__(self):
                self.props = {}

            def load(self, _path):
                pass

            def switchtolayout(self):
                pass

            def setnamed(self, target, prop, value):
                setnamed_calls.append((target, prop, value))
                self.props[(target, prop)] = value

            def getnamed(self, target, prop):
                return self.props[(target, prop)]

            def save(self, _path):
                pass

            def findmodes(self):
                return 1

            def getdata(self, _region, name):
                return {"neff": 2.44, "ng": 4.1, "overlap": 0.99, "TE polarization fraction": 0.98, "loss": 150.0}.get(name)

        @contextmanager
        def stub_session(*_args, **_kwargs):
            yield StubApp()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "source.lms"
            src.write_bytes(b"mock-lms")
            mapping_file = root / "mapping.json"
            mapping_file.write_text(
                json.dumps({"approved_parameters": {"width": ["core", "x span", "um"]}}),
                encoding="utf-8",
            )
            job = root / "job.json"
            res_file = root / "result.json"

            # Approved unit (um): preflight passes, mapping passes, solver stub receives 0.5e-6 m.
            job.write_text(
                json.dumps({"spec": base_spec, "execution_mode": "lumerical", "budget": {"max_trials": 2}}),
                encoding="utf-8",
            )
            args = [
                "execute", "--job-file", str(job), "--result-file", str(res_file),
                "--work-dir", str(root), "--source-file", str(src),
            ]
            with (
                patch.dict(os.environ, {"LUMERICAL_MAPPING_FILE": str(mapping_file)}),
                patch.object(runner, "session", stub_session),
                patch.object(sys, "argv", args),
            ):
                rc = execute.main()
            self.assertEqual(rc, 0, res_file.read_text(encoding="utf-8"))
            self.assertIn(("core", "x span", 5e-7), setnamed_calls)

            # Unapproved unit (nm when mapping approves um): must still be rejected with SCHEMA_ERROR.
            setnamed_calls.clear()
            bad_spec = deepcopy(base_spec)
            bad_spec["parameters"][0]["unit"] = "nm"
            bad_spec["candidates"][0]["values"]["width"] = 500.0
            job.write_text(
                json.dumps({"spec": bad_spec, "execution_mode": "lumerical", "budget": {"max_trials": 2}}),
                encoding="utf-8",
            )
            with (
                patch.dict(os.environ, {"LUMERICAL_MAPPING_FILE": str(mapping_file)}),
                patch.object(runner, "session", stub_session),
                patch.object(sys, "argv", args),
                patch("traceback.print_exc"),
            ):
                rc = execute.main()
            self.assertEqual(rc, 1)
            payload = json.loads(res_file.read_text(encoding="utf-8"))
            self.assertIn("Unapproved or duplicate target", payload["error"])
            self.assertEqual(payload["diagnostic"]["code"], "SCHEMA_ERROR")
            self.assertEqual(setnamed_calls, [])

    def test_m3_tightened_max_delta_k_propagates_to_heat_and_fde(self):
        # M3(b): Tightened max_delta_k=100 (400 K cap) fails thermal_summary.domain_ok in HEAT and MODE FDE.
        heat_spec = {
            "version": "2.0",
            "template": "universal-lumerical-v2",
            "engine": "heat",
            "device_pack": "thermal_phase_shifter",
            "execution_mode": "demo",
            "max_trials": 1,
            "project_source": {
                "mode": "parameterized_builder",
                "builder_id": "tin_top_heater",
                "stack_id": "soi_220nm",
                "pdk": dict(LIMITS, max_delta_k=100.0),
            },
            "parameters": [{"name": "heater_power_mw", "target_object": "heater", "property": "power", "unit": "mW", "bounds": [0.5, 200.0]}],
            "candidates": [{"id": "hot", "values": {"heater_power_mw": 80.0}}],
            "corners": [{"id": "nominal", "offsets": {}}],
            "goals_v2": [{"id": "p_pi", "metric": "p_pi_mw", "comparator": "lte", "threshold": 100.0}],
        }
        with tempfile.TemporaryDirectory() as folder:
            heat_res = HeatSolverAdapter(heat_spec).run(heat_spec, work_dir=Path(folder))
            self.assertGreater(heat_res["thermal_summary"]["max_k"], 400.0)
            self.assertLess(heat_res["thermal_summary"]["max_k"], 750.0)
            self.assertFalse(heat_res["thermal_summary"]["domain_ok"])

            mat_path = Path(folder) / "hot.mat"
            write_thermal_mat(
                mat_path,
                x_m=[-1e-6, 1e-6],
                y_m=[-1e-6, 1e-6],
                t_k=[[300.0, 500.0], [320.0, 520.0]],
                core_mask=[[0.0, 1.0], [0.0, 1.0]],
                domain_mask=[[1.0, 1.0], [1.0, 1.0]],
                metadata={
                    "coordinate_system": REQUIRED_COORDINATE_SYSTEM,
                    "orientation": "x_horizontal_y_vertical",
                    "length_unit": "m",
                    "temperature_unit": "K",
                    "fixed_drive_mw": 20.0,
                    "candidate_id": "hot",
                    "corner_id": "nominal",
                    "provenance": "analytic-demo",
                    "heater_length_um": 200.0,
                    "stack_id": "soi_220nm",
                },
            )
            fde_spec = deepcopy(CASES["pml"])
            del fde_spec["solver_settings"]
            fde_spec["project_source"]["pdk"] = dict(LIMITS, max_delta_k=100.0)
            fde_spec["upstream_artifacts"] = [{"role": "temperature_map", "asset_id": "tmap_1"}]
            fde_res = ModeFDESolverAdapter(fde_spec).run(
                fde_spec, work_dir=Path(folder), upstream_files={"tmap_1": mat_path}
            )
            self.assertFalse(fde_res["thermal_summary"]["domain_ok"])

    def test_execute_before_adapter(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(execute, "select") as select:
            job, result = Path(folder)/"job", Path(folder)/"result"
            for spec in CASES.values():
                job.write_text(json.dumps(dict(spec=spec, execution_mode="demo", budget=dict(max_trials=2))))
                args = ["execute", "--job-file", str(job), "--result-file", str(result), "--work-dir", folder]
                with patch.object(sys, "argv", args), patch("traceback.print_exc"):
                    self.assertEqual(execute.main(), 1)
                payload = json.loads(result.read_text())
                self.assertEqual(payload["diagnostic"]["code"], "GUARDRAIL_REJECTED")
            select.assert_not_called()

    def test_protocol(self):
        schema = json.loads((ROOT / "packages/contracts/diagnostics.v1.schema.json").read_text())
        validator = Draft202012Validator(schema)
        for code in ("SCHEMA_ERROR", "GUARDRAIL_REJECTED", "PHYSICS_ANOMALY", "DRC_VIOLATION"):
            violations = [dict(rule="r" * 400, count=1, summary="s" * 400)] if code == "DRC_VIOLATION" else []
            for attempt in (1, 3):
                report = diagnosis(code, "x" * 500, attempt=attempt, violations=violations)
                validator.validate(report)
                self.assertEqual(len(report["diagnostic"]["message"]), 300)
                self.assertNotRegex(report["suggested_action"], r"\d")
                if attempt == 3:
                    self.assertEqual(report["diagnostic"]["recommended_action"], "human_review")
                    self.assertFalse(report["diagnostic"]["retryable"])
        report["diagnostic"]["violations"] = []
        self.assertFalse(validator.is_valid(report))
        # L1: suggested_action enum blocks full-width and Arabic-Indic digit bypasses.
        for bad_action in ("Review ５００", "Review ٥٠٠", "Set width to wider value"):
            bad = diagnosis("GUARDRAIL_REJECTED", "Test")
            bad["suggested_action"] = bad_action
            self.assertFalse(validator.is_valid(bad), bad_action)

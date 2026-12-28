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
from photonpilot_worker.guardrails import CATALOG, LIMITS, contract, diagnosis, preflight_guardrails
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

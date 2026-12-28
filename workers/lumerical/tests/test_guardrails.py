import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator
from photonpilot_worker import execute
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
            violations = [dict(rule="spacing", count=1, summary="Overlap")] if code == "DRC_VIOLATION" else []
            for attempt in (1, 3):
                report = diagnosis(code, "Test", attempt=attempt, violations=violations)
                validator.validate(report)
                self.assertNotRegex(report["suggested_action"], r"\d")
                if attempt == 3:
                    self.assertEqual(report["diagnostic"]["recommended_action"], "human_review")
                    self.assertFalse(report["diagnostic"]["retryable"])
        report["diagnostic"]["violations"] = []
        self.assertFalse(validator.is_valid(report))

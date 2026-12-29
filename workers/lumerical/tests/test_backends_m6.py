"""P2a-1 only. Never discover or open a native host."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from photonpilot_worker import cli
from photonpilot_worker.engines import parse_sparam, read_thermal_mat
from photonpilot_worker.guardrails import CATALOG, backend_key, preflight_guardrails
from photonpilot_worker.mcp_server import dispatch
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, validate_result_v2
from photonpilot_worker.solvers import registry, select
from photonpilot_worker.solvers.l1_fdms import DependencyMissing, deps

from benchmarks.photonbench_mini.l2_reference import (
    L1, L2, LICENSED, OFFLINE, compare, measurements, offline_run, paired_report,
)
from benchmarks.photonbench_mini.m6_workstation import (
    JobHooks, SUITE, case_spec, external_directory, release_drill, run_suite,
)


def waveguide():
    return case_spec(next(case for case in SUITE if case.name == "waveguide"))


class BackendTest(unittest.TestCase):
    def test_dispatch_schema_and_explicit_cost(self):
        spec = dict(waveguide(), fidelity_tier=L1, solver_backend="l1_scipy_fdms")
        del spec["max_cost_units"]
        for bad in [spec, dict(waveguide(), solver_backend="l0_analytic\n"),
                    dict(waveguide(), engine="bad"), dict(waveguide(), execution_mode="bad")]:
            self.assertEqual(preflight_guardrails(bad)["diagnostic"]["code"], "SCHEMA_ERROR")
        self.assertEqual(preflight_guardrails(dict(spec, max_cost_units=9))["diagnostic"]["code"],
                         "GUARDRAIL_REJECTED")
        self.assertEqual(preflight_guardrails(dict(spec, max_cost_units=10))["status"], "ok")

    def test_full_matrix(self):
        self.assertEqual(len(registry._REGISTRY), 18)
        for case in SUITE:
            for tier, backend in [("L0_analytic", "l0_analytic"),
                                  (L1, "l1_scipy_fvm" if case.engine == "heat" else "l1_scipy_fdms"),
                                  (L2, "l2_lumerical_native")]:
                spec = case_spec(case, licensed=tier == L2)
                spec.update(fidelity_tier=tier, max_cost_units=100)
                del spec["solver_backend"]
                self.assertEqual(backend_key(spec), (case.engine, tier, backend))
                self.assertEqual(select(spec).backend_id, backend)
                spec["solver_backend"] = backend
                self.assertEqual(preflight_guardrails(spec)["backend_id"], backend)
                for key in CATALOG["solver_backends"].keys() - {backend}:
                    bad = dict(spec, solver_backend=key)
                    self.assertEqual(preflight_guardrails(bad)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
                    with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                        select(bad)

    def test_cli_mcp_and_result_binding(self):
        spec = waveguide()
        result = offline_run(spec)["result"]
        self.assertEqual(result["backend_id"], "l0_analytic")
        for bad in (dict(result, backend_id="l1_scipy_fdms"),
                    {k: v for k, v in result.items() if k != "backend_id"}):
            with self.assertRaisesRegex(ValueError, "backend"):
                validate_result_v2(bad, spec)
        del result["backend_id"]
        del spec["solver_backend"]
        validate_result_v2(result, spec)  # legacy evidence
        for key in ("fidelity_tier", "max_cost_units"):
            del spec[key]
        self.assertEqual(cli.preflight(spec)["backend_id"], "l0_analytic")
        for value, expected in [(None, "SCHEMA_ERROR"), ("", "SCHEMA_ERROR"), ("BAD", "SCHEMA_ERROR"),
                                ("unknown", "GUARDRAIL_REJECTED"), ("l2_lumerical_native", "GUARDRAIL_REJECTED")]:
            bad = dict(spec, solver_backend=value)
            for tool in ("preflight_check", "preflight_guardrails"):
                self.assertEqual(dispatch(tool, {"spec": bad}, None)["diagnostic"]["code"], expected)

    def test_absent_plugins_and_dependencies_cannot_downgrade(self):
        spec = dict(waveguide(), fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        with patch.object(registry, "deps", side_effect=DependencyMissing("missing")):
            with self.assertRaises(DependencyMissing):
                select(spec).run(spec)
        with patch.dict(registry._REGISTRY), patch.dict(CATALOG["solver_backends"]["l1_femwell"], enabled=True):
            plugin = dict(spec, solver_backend="l1_femwell")
            with self.assertRaises(DependencyMissing):
                select(plugin)
            runner = Mock(side_effect=DependencyMissing("missing plugin environment"))
            registry.register("l1_femwell", runner)
            with self.assertRaisesRegex(DependencyMissing, "plugin environment"):
                select(plugin).run(plugin)
            runner.assert_called_once()
            with self.assertRaises(ValueError):
                registry.register("l1_femwell", runner)
        native = dict(spec, execution_mode="lumerical", fidelity_tier=L2,
                      solver_backend="l2_lumerical_native", max_cost_units=100)
        with TemporaryDirectory() as folder, patch("photonpilot_worker.engines.session.load_api",
                                                   side_effect=ImportError("missing")):
            with self.assertRaises(DependencyMissing):
                select(native).run(native, work_dir=Path(folder))


class WorkstationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        block = patch("photonpilot_worker.engines.session.load_api", side_effect=AssertionError("native API"))
        block.start()
        self.addCleanup(block.stop)

    def test_refuse_workstation_and_in_tree_outputs(self):
        runner = Mock()
        with self.assertRaises(DependencyMissing):
            run_suite(self.root / "blocked", licensed=True, runner=runner)
        runner.assert_not_called()
        self.assertFalse((self.root / "blocked").exists())
        with self.assertRaisesRegex(ValueError, "outside"):
            external_directory(Path(__file__).parent / "forbidden")
        with self.assertRaises(ValueError):
            offline_run(case_spec(SUITE[0], licensed=True))

    def test_job_object_and_license_rechecked_separately(self):
        self.assertEqual(release_drill(None)["status"], "not_run")
        for count, held, killed, status in [(1, False, True, "failed"), (0, True, True, "failed"),
                                            (0, False, False, "failed"), (0, False, True, "cleared")]:
            hooks = JobHooks("stub", Mock(side_effect=[2, 0, count]), Mock(side_effect=[True, False, held]),
                             Mock(return_value=killed))
            self.assertEqual(release_drill(hooks)["status"], status)
            hooks.terminate_job.assert_called_once_with("stub")
        hooks = JobHooks("stub", Mock(return_value=0), Mock(return_value=True), Mock())
        with self.assertRaises(ValueError):
            release_drill(hooks)
        hooks.terminate_job.assert_not_called()

    def test_schedule_artifact_chain_and_mesh(self):
        runner = Mock(wraps=offline_run)
        hooks = JobHooks("stub", Mock(side_effect=[2, 0, 0]), Mock(side_effect=[True, False, False]),
                         Mock(return_value=True))
        report = run_suite(self.root / "m6", runner=runner, hooks=hooks)
        self.assertEqual(report["reference_source"], OFFLINE)
        self.assertEqual(report["release_drill"]["status"], "cleared")
        self.assertEqual(runner.call_count, 11)
        self.assertEqual(len({r["spec"]["engine"] for r in report["cases"].values()}), 6)
        for name, role in [("hot_mode", "temperature_map"), ("circuit", "sparam_compact_model")]:
            ref = report["cases"][name]["spec"]["upstream_artifacts"][0]
            self.assertEqual(ref["role"], role)
            self.assertEqual(len(ref["sha256"]), 64)
        root = self.root / "m6"
        mat = read_thermal_mat(next(root.glob("*.mat")))
        model = parse_sparam(next(root.glob("*.sparam")).read_text(encoding="utf-8"))
        for artifact in (mat, model):
            self.assertEqual(artifact["metadata"]["backend_id"], "l0_analytic")
            self.assertEqual(artifact["metadata"]["fidelity_tier"], "L0_analytic")
        self.assertIs(mat["metadata"]["domain_ok"], True)
        for name in ("heater", "hot_mode"):
            self.assertTrue(report["cases"][name]["result"]["thermal_summary"]["domain_ok"])
        self.assertEqual(len(report["mesh_comparison"]), 6)
        for row in report["mesh_comparison"]:
            self.assertEqual(row["absolute_delta"], abs(row["coarse"] - row["fine"]))
        with self.assertRaises(FileExistsError):
            run_suite(self.root / "m6")

    def test_reference_binding_and_raw_evidence(self):
        ref = offline_run(waveguide())
        ref["spec"]["candidates"][0]["values"]["width"] = 800
        with self.assertRaisesRegex(ValueError, "execution evidence"):
            measurements(ref, "L0_analytic")
        for case, metric, altered, field in (
                ("waveguide", "neff", 99, "mode_table"),
                ("mmi_1x2_mode_eme", "IL_max_db", -99, "s_matrix"),
                ("heater", "max_t_heater_k", 301, "thermal_summary")):
            spec = case_spec(next(c for c in SUITE if c.name == case))
            good = offline_run(spec)
            for missing in (True, False):
                bad = deepcopy(good)
                if missing:
                    del bad["result"][field]
                else:
                    bad["result"]["candidate_results"][0]["metrics_map"][metric] = altered
                # Even a freshly hashed record must agree with its raw measurements.
                attach_evidence_v2(spec, bad["result"])
                with self.assertRaisesRegex(ValueError, "evidence|grid|extrema"):
                    measurements(bad, "L0_analytic")

    def test_contradictory_licensed_claims(self):
        record = offline_run(waveguide())
        record["spec"].update(execution_mode="lumerical", solver_backend="l2_lumerical_native",
                              fidelity_tier=L2, max_cost_units=100)
        result = record["result"]
        result.update(backend_id="l2_lumerical_native", fidelity_tier=L2, estimated_unit_cost=100,
                      provenance="lumerical", validation_status="needs_review")
        archive = dict(format="photonbench-reference-v1", reference_source=LICENSED,
                       workstation_run_id="test", solver_version="test", provenance="lumerical",
                       validation_status="needs_review", cases={"waveguide": record})
        path = self.root / "contradictory.json"
        for adapter, reason in (("mode_fde_analytic_demo", "solver_adapter"),
                                ("heat_lumerical", "solver_adapter"),
                                ("mode_fde_lumerical", "Synthetic declaration")):
            result["solver_adapter"] = adapter
            attach_evidence_v2(record["spec"], result)
            path.write_text(json.dumps(archive), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, reason):
                paired_report(path)

    def test_uploaded_mmi_and_descending_grid(self):
        spec = case_spec(SUITE[0])
        spec.update(project_source=dict(mode="uploaded_asset", asset_id="asset"), source_asset_id="asset")
        record = offline_run(spec)
        before = measurements(record, "L0_analytic")
        record["result"]["s_matrix"].reverse()
        attach_evidence_v2(spec, record["result"])
        self.assertEqual(measurements(record, "L0_analytic"), before)
        del record["result"]["s_matrix"][0]["outputs"]["p3"]
        attach_evidence_v2(spec, record["result"])
        with self.assertRaisesRegex(ValueError, "port mapping"):
            measurements(record, "L0_analytic")

    def test_invalid_heat_cannot_supply_a_reference_or_restore_domain(self):
        heater, hot_mode = (next(c for c in SUITE if c.name == name) for name in ("heater", "hot_mode"))
        spec = case_spec(heater)
        del spec["solver_settings"]  # original truncated domain
        bad = offline_run(spec, work_dir=self.root)
        self.assertFalse(bad["result"]["thermal_summary"]["domain_ok"])
        self.assertGreater(bad["result"]["candidate_results"][0]["metrics_map"]["boundary_flux_ratio"], .05)
        with self.assertRaisesRegex(ValueError, "physically_invalid"):
            measurements(bad, "L0_analytic")
        path = next((self.root / "artifacts").glob("*.mat"))
        self.assertIs(read_thermal_mat(path)["metadata"]["domain_ok"], False)
        downstream = case_spec(hot_mode)
        downstream["upstream_artifacts"] = [dict(asset_id="heater", role="temperature_map",
                                                 sha256=sha256(path.read_bytes()).hexdigest())]
        hot = offline_run(downstream, upstream_files={"heater": path})
        self.assertFalse(hot["result"]["thermal_summary"]["domain_ok"])
        self.assertEqual(hot["result"]["physics_status"], "physically_invalid")
        runner = Mock(return_value=bad)
        with patch("benchmarks.photonbench_mini.m6_workstation.SUITE", (heater, hot_mode)), \
                patch("benchmarks.photonbench_mini.m6_workstation.case_spec", return_value=spec):
            with self.assertRaisesRegex(ValueError, "physically_invalid"):
                run_suite(self.root / "blocked", runner=runner)
        runner.assert_called_once()
        self.assertFalse((self.root / "blocked/hot_mode").exists())

    def test_mock_l2_adapter_pair_is_always_offline(self):
        from types import SimpleNamespace
        from test_passive_engines import MockLumericalHost

        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")
        spec = dict(waveguide(), execution_mode="lumerical", solver_backend="l2_lumerical_native",
                    fidelity_tier=L2, max_cost_units=100)
        result = select(spec).run(spec, api=SimpleNamespace(MODE=MockLumericalHost), work_dir=self.root)
        ref = dict(mock_session=True, spec=spec, result=attach_evidence_v2(spec, result), elapsed_s=1.25)
        proxy = offline_run(dict(spec, execution_mode="demo", solver_backend="l1_scipy_fdms",
                                 fidelity_tier=L1, max_cost_units=10))
        pair = compare(proxy, ref, OFFLINE)
        self.assertEqual(pair["reference"]["fidelity_tier"], L2)
        self.assertEqual(pair["reference"]["solver_adapter"], "mode_fde_lumerical")
        self.assertEqual(pair["proxy"]["solver_adapter"], "mode_fde_l1_fdms")
        self.assertEqual(pair["reference"]["provenance"], "analytic-demo")
        self.assertEqual(pair["reference"]["validation_status"], "demo_only")
        self.assertEqual(pair["reference"]["estimated_cost_units"], 100)
        self.assertEqual(pair["proxy"]["estimated_cost_units"], 10)
        self.assertAlmostEqual(pair["errors"][0]["reference"], 2.445)
        with self.assertRaisesRegex(ValueError, "mock session"):
            compare(proxy, ref, LICENSED)

    def test_external_reference_and_pairing(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")
        folder = self.root / "offline"
        cli.execute_bench("m6_offline", folder)
        path = folder / "reference.json"
        report = cli.execute_bench("paired", self.root / "pairs", path)
        self.assertEqual(report["reference_source"], OFFLINE)
        self.assertEqual(len(report["pairs"]), 11)
        for name, metric in [("waveguide", "neff"), ("heater", "peak_delta_t_k"),
                             ("mmi_2x2_fdtd_mesh3", "modal_total_transmission_min")]:
            pair = report["pairs"][name]
            self.assertEqual(pair["proxy"]["fidelity_tier"], L1)
            self.assertEqual(pair["reference"]["provenance"], "analytic-demo")
            self.assertIsNone(pair["reference"]["actual_cost"])
            row = next(r for r in pair["errors"] if r["metric"] == metric)
            self.assertAlmostEqual(row["absolute_error"], abs(row["proxy"] - row["reference"]))
        data = json.loads(path.read_text(encoding="utf-8"))
        ref = data["cases"]["waveguide"]
        left = deepcopy(ref)
        left["spec"]["candidates"][0]["values"]["width"] += 1
        with self.assertRaisesRegex(ValueError, "Mismatched physical"):
            compare(left, ref, OFFLINE)
        with self.assertRaisesRegex(ValueError, "tier"):
            measurements(ref, L2)
        fake = dict(data, reference_source=LICENSED, solver_version="stub", workstation_run_id="stub")
        path.write_text(json.dumps(fake), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "provenance"):
            paired_report(path)
        path.write_text(json.dumps(data), encoding="utf-8")
        next(folder.glob("*.sparam")).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            paired_report(path)

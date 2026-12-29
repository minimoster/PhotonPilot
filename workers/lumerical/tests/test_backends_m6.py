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
    CALIBRATION_MODE_LICENSED,
    CALIBRATION_MODE_OPEN,
    L1,
    L2,
    LICENSED,
    OFFLINE,
    _error_row,
    build_pairing_contract,
    compare,
    fingerprint,
    measurements,
    offline_run,
    open_source_paired_report,
    paired_report,
    summarize_pairs,
)
from benchmarks.photonbench_mini.m6_workstation import (
    JobHooks, SUITE, case_pairing_contract, case_spec, external_directory, release_drill, run_suite,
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


class PairingContractAndStatsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        block = patch("photonpilot_worker.engines.session.load_api", side_effect=AssertionError("native API"))
        block.start()
        self.addCleanup(block.stop)

    def test_circuit_and_mmi_native_offline_port_and_formula_parity(self):
        from photonpilot_worker.engines import InterconnectSolverAdapter, write_sparam
        from test_v261_native_regressions import _make_api

        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        # 1) All M6 suite cases expose complete locked pairing contracts.
        for case in SUITE:
            contract = case_pairing_contract(case)
            for field in (
                "excitation_port",
                "signal_ports",
                "mode_order",
                "polarization",
                "reference_planes",
                "wavelength_grid_nm",
                "metric_formula",
            ):
                self.assertIn(field, contract)
            if case.name == "circuit":
                self.assertEqual(contract["excitation_port"], "p1")
                self.assertEqual(contract["signal_ports"], ["p2"])
                self.assertEqual(contract["reference_planes"]["topology"], "1x2_splitter_y_branch_mzi")
            elif case.name.startswith("mmi_1x2"):
                self.assertEqual(contract["excitation_port"], "p1")
                self.assertEqual(contract["signal_ports"], ["p2", "p3"])
            elif case.name.startswith("mmi_2x2"):
                self.assertEqual(contract["excitation_port"], "p1")
                self.assertEqual(contract["signal_ports"], ["p3", "p4"])

        # 2) Circuit (thermo_optic_mzi_switch + 3-port mmi_1x2 .sparam): native L2 and offline L0/L1 both use p1->p2
        #    and model the 1x2 splitter + 2 arms + 1x2 Y-branch combiner (NOT clamped ~3.01 dB on p3/p4).
        sp = self.root / "mmi_1x2.sparam"
        wls = (1545.0, 1547.5, 1550.0, 1552.5, 1555.0)
        write_sparam(
            sp,
            [
                {
                    "candidate_id": "baseline",
                    "corner_id": "nominal",
                    "wavelength_nm": wl,
                    "port_in": "p1",
                    "outputs": {"p1": [0.02, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]},
                }
                for wl in wls
            ],
            ports=["p1", "p2", "p3"],
        )
        sp_sha = sha256(sp.read_bytes()).hexdigest()
        circuit_case = next(c for c in SUITE if c.name == "circuit")
        l1_spec = case_spec(circuit_case)
        l1_spec.update(
            execution_mode="demo",
            fidelity_tier=L1,
            solver_backend="l1_scipy_fdms",
            max_cost_units=10,
            upstream_artifacts=[dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)],
        )
        l1_rec = offline_run(l1_spec, upstream_files={"mmi_1x2_mode_eme": sp})
        self.assertEqual(l1_rec["pairing_contract"]["excitation_port"], "p1")
        self.assertEqual(l1_rec["pairing_contract"]["signal_ports"], ["p2"])
        for sample in l1_rec["result"]["s_matrix"]:
            self.assertEqual(set(sample["outputs"]), {"p1", "p2"})
        il_l1 = l1_rec["result"]["candidate_results"][0]["metrics_map"]["insertion_loss_db"]
        # 2 * 0.68^2 = 0.9248 -> ~0.34 dB splitter excess + ~0.032 dB arm loss (~0.37 dB), never ~3.01 dB.
        self.assertLess(il_l1, 0.6)
        self.assertGreater(il_l1, 0.2)

        l2_spec = case_spec(circuit_case, licensed=True)
        l2_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
        ona_tr = {
            "wavelength_nm": list(wls),
            "TE0 transmission": [0.958 + 0j] * len(wls),
        }
        l2_res = InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
            l2_spec, work_dir=self.root / "icp_l2", upstream_files={"mmi_1x2_mode_eme": sp}
        )
        l2_rec = dict(mock_session=True, spec=l2_spec, result=attach_evidence_v2(l2_spec, l2_res), elapsed_s=0.4)
        pair = compare(l1_rec, l2_rec, OFFLINE)
        self.assertEqual(pair["pairing_contract"]["signal_ports"], ["p2"])
        il_row = next(e for e in pair["errors"] if e["metric"] == "insertion_loss_db")
        self.assertEqual(il_row["unit"], "dB")
        self.assertIsNone(il_row["rel_err_pct"])
        self.assertEqual(il_row["rel_err_omitted_reason"], "db_metric_uses_abs_delta")
        self.assertLess(il_row["abs_err"], 0.1)

        # 3) Legacy 4-port (p3/p4) circuit record cannot pair with 2-port (p2) native circuit record.
        mismatched = deepcopy(l1_rec)
        mismatched.pop("pairing_contract", None)
        for sample in mismatched["result"]["s_matrix"]:
            sample["outputs"] = {"p1": [0.02, 0.0], "p2": [0.002, 0.0], "p3": [0.7, 0.0], "p4": [0.01, 0.0]}
        attach_evidence_v2(mismatched["spec"], mismatched["result"])
        with self.assertRaisesRegex(ValueError, "Pairing contract mismatch on .*signal_ports"):
            compare(mismatched, l2_rec, OFFLINE)

    def test_pairing_contract_rejects_port_mode_plane_wavelength_and_formula_mismatches(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        mmi_case = next(c for c in SUITE if c.name == "mmi_2x2_fdtd")
        ref_spec = case_spec(mmi_case, mesh=2)
        ref = offline_run(ref_spec)
        cand_spec = case_spec(mmi_case, mesh=3)
        cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        cand = offline_run(cand_spec)

        # Different numerical mesh_accuracy (2 vs 3) with identical physical inputs & pairing_contract MUST pair,
        # and numerical_settings are recorded separately on each side.
        self.assertEqual(fingerprint(cand["spec"]), fingerprint(ref["spec"]))
        pair = compare(cand, ref, OFFLINE)
        self.assertEqual(pair["reference"]["numerical_settings"]["mesh_accuracy"], 2)
        self.assertEqual(pair["proxy"]["numerical_settings"]["mesh_accuracy"], 3)
        self.assertEqual(pair["proxy"]["numerical_settings"]["eim_dx_um"], 0.035)

        # Mutating any locked pairing_contract field MUST reject pairing with explicit ValueError.
        for field, bad_value in (
            ("excitation_port", "p2"),
            ("signal_ports", ["p2", "p3"]),
            ("mode_order", 2),
            ("polarization", "TM0"),
            ("reference_planes", {"definition": "shifted", "port_offset_from_body_um": 5.0}),
            ("wavelength_grid_nm", [1545.0, 1550.0, 1555.0]),
            ("metric_formula", {"IL_max_db": "wrong_formula"}),
        ):
            with self.subTest(field=field):
                bad = deepcopy(cand)
                bad["pairing_contract"][field] = bad_value
                with self.assertRaisesRegex(ValueError, f"Pairing contract mismatch.*{field}"):
                    compare(bad, ref, OFFLINE)

        # Spec-level wavelength grid mismatch also rejects on wavelength_grid_nm.
        wl_spec = deepcopy(cand_spec)
        wl_spec["wavelength_nm"] = dict(start=1545, stop=1555, points=3)
        wl_cand = offline_run(wl_spec)
        with self.assertRaisesRegex(ValueError, "Pairing contract mismatch.*wavelength_grid_nm"):
            compare(wl_cand, ref, OFFLINE)

    def test_scientific_error_rules_db_and_near_zero_reference(self):
        # dB loss metrics always use absolute dB delta and omit misleading relative %.
        for db_metric in ("IL_max_db", "insertion_loss_db", "modal_excess_loss_max_db", "imbalance_max_db"):
            row = _error_row("c0", "nominal", db_metric, 0.35, 0.20)
            self.assertEqual(row["unit"], "dB")
            self.assertEqual(row["primary_error_kind"], "abs_db")
            self.assertAlmostEqual(row["abs_err"], 0.15, places=12)
            self.assertAlmostEqual(row["absolute_error"], 0.15, places=12)
            self.assertIsNone(row["rel_err_pct"])
            self.assertIsNone(row["relative_error"])
            self.assertEqual(row["rel_err_omitted_reason"], "db_metric_uses_abs_delta")

        # Near-zero non-dB references (|ref| < 1e-3) omit misleading relative %.
        for near_zero in (0.0, 5e-4, -9e-4):
            row = _error_row("c0", "nominal", "peak_delta_t_k", 0.05, near_zero)
            self.assertEqual(row["unit"], "K")
            self.assertAlmostEqual(row["abs_err"], abs(0.05 - near_zero), places=12)
            self.assertIsNone(row["rel_err_pct"])
            self.assertIsNone(row["relative_error"])
            self.assertEqual(row["rel_err_omitted_reason"], "near_zero_reference")

        # Regular non-dB metrics report both abs_err and exact rel_err_pct.
        row = _error_row("c0", "nominal", "neff", 2.60, 2.50)
        self.assertEqual(row["unit"], "1")
        self.assertAlmostEqual(row["abs_err"], 0.10, places=12)
        self.assertAlmostEqual(row["rel_err_pct"], 4.0, places=12)
        self.assertIsNone(row["rel_err_omitted_reason"])

    def test_grouped_summary_stats_rejection_rate_and_open_source_guard(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        # 1) Exact independent recomputation of median, p95, max, and rejection_rate by (device_pack, stack_id, metric).
        synthetic_pairs = {
            "m1": dict(device_pack="mmi_splitter", stack_id="soi_220nm", errors=[_error_row("c0", "nominal", "IL_max_db", 3.1, 3.0)]),
            "m2": dict(device_pack="mmi_splitter", stack_id="soi_220nm", errors=[_error_row("c0", "nominal", "IL_max_db", 3.3, 3.0)]),
            "m3": dict(device_pack="mmi_splitter", stack_id="soi_220nm", errors=[_error_row("c0", "nominal", "IL_max_db", 3.5, 3.0)]),
            "m4": dict(device_pack="mmi_splitter", stack_id="soi_220nm", errors=[_error_row("c0", "nominal", "IL_max_db", 3.9, 3.0)]),
            "m5": dict(device_pack="mmi_splitter", stack_id="soi_220nm", errors=[_error_row("c0", "nominal", "IL_max_db", 4.1, 3.0)]),
            "w1": dict(device_pack="strip_waveguide", stack_id="soi_220nm", errors=[_error_row("c0", "nominal", "neff", 2.6, 2.8)]),
        }
        rejected = {
            "m_bad": dict(device_pack="mmi_splitter", stack_id="soi_220nm", reason="gate rejected"),
            "w_sin": dict(device_pack="strip_waveguide", stack_id="sin_400nm", reason="GUARDRAIL_REJECTED"),
        }
        summary = summarize_pairs(synthetic_pairs, rejected)
        rows = {(r["device_pack"], r["stack_id"], r["metric"]): r for r in summary["by_pack_stack_metric"]}
        mmi_row = rows[("mmi_splitter", "soi_220nm", "IL_max_db")]
        # Sorted abs_errs = [0.1, 0.3, 0.5, 0.9, 1.1]: median=0.5, p95=0.9 + 0.8*(1.1-0.9)=1.06, max=1.1, rejection_rate=1/6.
        self.assertEqual(mmi_row["count"], 5)
        self.assertEqual(mmi_row["unit"], "dB")
        self.assertAlmostEqual(mmi_row["median_abs_err"], 0.5, places=12)
        self.assertAlmostEqual(mmi_row["p95_abs_err"], 1.06, places=12)
        self.assertAlmostEqual(mmi_row["max_abs_err"], 1.1, places=12)
        self.assertAlmostEqual(mmi_row["rejection_rate"], 1.0 / 6.0, places=12)

        sin_row = rows[("strip_waveguide", "sin_400nm", None)]
        self.assertEqual(sin_row["count"], 0)
        self.assertEqual(sin_row["rejection_rate"], 1.0)
        self.assertAlmostEqual(summary["overall"]["rejection_rate"], 2.0 / 8.0, places=12)

        # 2) End-to-end M6 offline -> open_source_paired_report + allow_case_rejections with sin_400nm case.
        folder = self.root / "m6_open"
        ref_report = run_suite(folder)
        self.assertEqual(ref_report["calibration_mode"], CALIBRATION_MODE_OPEN)
        self.assertIs(ref_report["commercial_dependency"], False)
        ref_path = folder / "reference.json"

        open_report = open_source_paired_report(ref_path)
        self.assertEqual(open_report["calibration_mode"], CALIBRATION_MODE_OPEN)
        self.assertIs(open_report["commercial_dependency"], False)
        self.assertEqual(open_report["summary"]["overall"]["paired_cases"], 11)
        self.assertEqual(open_report["summary"]["overall"]["rejection_rate"], 0.0)
        self.assertTrue(open_report["summary"]["by_pack_stack_metric"])

        # Add a sin_400nm L0 case to verify L1 guardrail rejection feeds rejection_rate cleanly when allowed.
        sin_spec = waveguide()
        sin_spec["project_source"]["stack_id"] = "sin_400nm"
        sin_spec["candidates"][0]["values"]["width"] = 1000.0
        sin_spec["goals_v2"][0]["threshold"] = 1.6
        sin_rec = offline_run(sin_spec)
        archive = json.loads(ref_path.read_text(encoding="utf-8"))
        archive["cases"]["waveguide_sin"] = sin_rec
        mixed_path = folder / "mixed_reference.json"
        mixed_path.write_text(json.dumps(archive), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "soi_220nm|backend|stack"):
            paired_report(mixed_path)
        partial = open_source_paired_report(mixed_path, allow_case_rejections=True)
        self.assertIn("waveguide_sin", partial["rejected_cases"])
        self.assertAlmostEqual(partial["summary"]["overall"]["rejection_rate"], 1.0 / 12.0, places=12)
        by_ps = {(r["device_pack"], r["stack_id"]): r for r in partial["summary"]["by_pack_stack"]}
        self.assertEqual(by_ps[("strip_waveguide", "sin_400nm")]["rejection_rate"], 1.0)
        self.assertEqual(by_ps[("strip_waveguide", "soi_220nm")]["rejection_rate"], 0.0)

        # 3) open_source_paired_report rejects licensed archives and commercial upstream artifacts.
        licensed_archive = dict(
            archive,
            reference_source=LICENSED,
            provenance="lumerical",
            validation_status="needs_review",
            workstation_run_id="ws-1",
            solver_version="2026R1",
        )
        lic_path = folder / "licensed_reference.json"
        lic_path.write_text(json.dumps(licensed_archive), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "open-source chain cannot consume licensed"):
            open_source_paired_report(lic_path)
        self.assertEqual(CALIBRATION_MODE_LICENSED, "licensed_l2_calibration")

        # Tamper upstream .sparam metadata to provenance=lumerical (re-pinning sha256) -> open-source chain rejects!
        sp_file = next(folder.glob("*.sparam"))
        comm_text = sp_file.read_text(encoding="utf-8").replace("provenance: analytic-demo", "provenance: lumerical")
        comm_bytes = comm_text.encode("utf-8")
        comm_sha = sha256(comm_bytes).hexdigest()
        (folder / f"{comm_sha}.sparam").write_bytes(comm_bytes)
        comm_archive = json.loads(ref_path.read_text(encoding="utf-8"))
        c_rec = comm_archive["cases"]["circuit"]
        c_rec["spec"]["upstream_artifacts"][0]["sha256"] = comm_sha
        attach_evidence_v2(c_rec["spec"], c_rec["result"])
        comm_path = folder / "commercial_upstream.json"
        comm_path.write_text(json.dumps(comm_archive), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "commercial Lumerical upstream artifacts"):
            open_source_paired_report(comm_path)

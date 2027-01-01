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
        self.assertEqual(len(registry._REGISTRY), 20)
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
                    if tier == L1 and (key, case.name) in {("l1_sax_jax", "circuit"), ("l1_femwell", "waveguide")}:
                        self.assertEqual(select(dict(spec, solver_backend=key)).backend_id, key)
                        continue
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
        with patch.dict(registry._REGISTRY):
            plugin = dict(spec, solver_backend="l1_femwell")
            del registry._REGISTRY[backend_key(plugin)]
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
            "m_bad": dict(device_pack="mmi_splitter", stack_id="soi_220nm", metrics=["IL_max_db"], reason="gate rejected"),
            "w_sin": dict(device_pack="strip_waveguide", stack_id="sin_400nm", metrics=["neff"], reason="GUARDRAIL_REJECTED"),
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

        sin_row = rows[("strip_waveguide", "sin_400nm", "neff")]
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
        with self.assertRaisesRegex(ValueError, "commercial|lumerical"):
            open_source_paired_report(comm_path)

    def test_h1_non_default_and_asymmetric_mzi_arm_lengths_match_native_and_offline(self):
        from photonpilot_worker.engines import InterconnectSolverAdapter, write_sparam
        from test_v261_native_regressions import StrictV261Host, _make_api

        sp = self.root / "mmi_h1.sparam"
        wls = (1545.0, 1547.5, 1550.0, 1552.5, 1555.0)
        write_sparam(
            sp,
            [
                {
                    "candidate_id": "baseline",
                    "corner_id": "nominal",
                    "wavelength_nm": wl,
                    "port_in": "p1",
                    "outputs": {"p1": [0.01, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]},
                }
                for wl in wls
            ],
            ports=["p1", "p2", "p3"],
        )
        sp_sha = sha256(sp.read_bytes()).hexdigest()
        circuit_case = next(c for c in SUITE if c.name == "circuit")

        # 1) Non-default balanced arm_length_um=300, delta_length_um=0 -> native sets BOTH wg_arm_1 & wg_arm_2 to 300 um.
        StrictV261Host._run_snapshots.clear()
        bal_spec = case_spec(circuit_case, licensed=True)
        bal_spec["candidates"] = [{"id": "baseline", "values": {"arm_length_um": 300.0}}]
        bal_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
        ona_tr = {"wavelength_nm": list(wls), "TE0 transmission": [0.95 + 0j] * len(wls)}
        InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
            bal_spec, work_dir=self.root / "h1_bal", upstream_files={"mmi_1x2_mode_eme": sp}
        )
        snap_bal = StrictV261Host._run_snapshots[-1]
        self.assertAlmostEqual(float(snap_bal[("wg_arm_1", "length")]), 300e-6, places=12)
        self.assertAlmostEqual(float(snap_bal[("wg_arm_2", "length")]), 300e-6, places=12)

        # 2) Asymmetric arm_length_um=300, delta_length_um=25 -> native sets wg_arm_1=325 um, wg_arm_2=300 um,
        #    matching offline (arm_l + delta_l, arm_l) and producing wavelength-dependent MZI fringes offline.
        StrictV261Host._run_snapshots.clear()
        asym_spec = deepcopy(bal_spec)
        asym_spec["parameters"].append(
            {"name": "delta_length_um", "target_object": "wg_arm_2", "property": "delta length", "unit": "um", "bounds": [-500.0, 500.0]}
        )
        asym_spec["candidates"] = [{"id": "baseline", "values": {"arm_length_um": 300.0, "delta_length_um": 25.0}}]
        InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
            asym_spec, work_dir=self.root / "h1_asym", upstream_files={"mmi_1x2_mode_eme": sp}
        )
        snap_asym = StrictV261Host._run_snapshots[-1]
        self.assertAlmostEqual(float(snap_asym[("wg_arm_1", "length")]), 325e-6, places=12)
        self.assertAlmostEqual(float(snap_asym[("wg_arm_2", "length")]), 300e-6, places=12)

        off_asym = deepcopy(asym_spec)
        off_asym.update(execution_mode="demo", fidelity_tier="L0_analytic", solver_backend="l0_analytic", max_cost_units=1)
        off_res = offline_run(off_asym, upstream_files={"mmi_1x2_mode_eme": sp})["result"]
        p2_vals = [s["outputs"]["p2"][0] ** 2 + s["outputs"]["p2"][1] ** 2 for s in off_res["s_matrix"]]
        self.assertGreater(max(p2_vals) - min(p2_vals), 0.1)

    def test_h2_missing_splitter_s21_or_s31_rejected_on_both_native_and_offline(self):
        from photonpilot_worker.engines import InterconnectSolverAdapter, write_sparam
        from test_v261_native_regressions import _make_api

        wls = (1545.0, 1547.5, 1550.0, 1552.5, 1555.0)
        circuit_case = next(c for c in SUITE if c.name == "circuit")
        ona_tr = {"wavelength_nm": list(wls), "TE0 transmission": [0.95 + 0j] * len(wls)}

        for missing_port, present_outputs in (
            ("p3", {"p1": [0.01, 0.0], "p2": [0.68, 0.0]}),
            ("p2", {"p1": [0.01, 0.0], "p3": [0.68, 0.0]}),
        ):
            with self.subTest(missing_port=missing_port):
                sp = self.root / f"missing_{missing_port}.sparam"
                write_sparam(
                    sp,
                    [
                        {"candidate_id": "baseline", "corner_id": "nominal", "wavelength_nm": wl, "port_in": "p1", "outputs": present_outputs}
                        for wl in wls
                    ],
                    ports=["p1", "p2", "p3"],
                )
                sp_sha = sha256(sp.read_bytes()).hexdigest()

                # Offline L0/L1 must refuse missing branch (never fabricate 0.9 or residual power).
                off_spec = case_spec(circuit_case)
                off_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
                with self.assertRaisesRegex(ValueError, f"missing required transmission.*{missing_port}"):
                    offline_run(off_spec, upstream_files={"mmi_1x2_mode_eme": sp})

                # Native L2 must also refuse missing branch before running.
                nat_spec = case_spec(circuit_case, licensed=True)
                nat_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
                with self.assertRaisesRegex(ValueError, f"missing required transmission.*{missing_port}"):
                    InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                        nat_spec, work_dir=self.root / f"nat_missing_{missing_port}", upstream_files={"mmi_1x2_mode_eme": sp}
                    )

    def test_h3_open_source_rejects_commercial_backend_id_and_contradictory_labels(self):
        from photonpilot_worker.engines import write_thermal_mat

        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "h3_open"
        run_suite(folder)
        ref_path = folder / "reference.json"
        base_archive = json.loads(ref_path.read_text(encoding="utf-8"))

        # 1) .sparam with backend_id=l2_lumerical_native (even with analytic-demo provenance, or ONLY backend_id) must fail!
        sp_file = next(folder.glob("*.sparam"))
        sp_orig = sp_file.read_text(encoding="utf-8")
        for tag, mutated_text in (
            ("sparam_l2_backend", sp_orig.replace("backend_id: l0_analytic", "backend_id: l2_lumerical_native")),
            (
                "sparam_only_l2_backend",
                "\n".join(
                    ln for ln in sp_orig.splitlines()
                    if not ln.startswith("# provenance:") and not ln.startswith("# fidelity_tier:")
                ).replace("backend_id: l0_analytic", "backend_id: l2_lumerical_native") + "\n",
            ),
        ):
            with self.subTest(case=tag):
                raw_b = mutated_text.encode("utf-8")
                new_sha = sha256(raw_b).hexdigest()
                (folder / f"{new_sha}.sparam").write_bytes(raw_b)
                arch = deepcopy(base_archive)
                c_rec = arch["cases"]["circuit"]
                c_rec["spec"]["upstream_artifacts"][0]["sha256"] = new_sha
                attach_evidence_v2(c_rec["spec"], c_rec["result"])
                p = folder / f"{tag}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "commercial|l2_lumerical_native"):
                    open_source_paired_report(p)

        # 2) .mat with backend_id=l2_lumerical_native must fail!
        mat_file = next(folder.glob("*.mat"))
        mat_data = read_thermal_mat(mat_file)
        bad_meta = dict(mat_data["metadata"], backend_id="l2_lumerical_native")
        bad_mat = folder / "bad_backend.mat"
        info = write_thermal_mat(
            bad_mat,
            x_m=mat_data["x_m"],
            y_m=mat_data["y_m"],
            t_k=mat_data["T_K"],
            domain_mask=mat_data["domain_mask"],
            core_mask=mat_data["core_mask"],
            metadata=bad_meta,
        )
        pinned_mat = folder / f"{info['sha256']}.mat"
        bad_mat.replace(pinned_mat)
        arch_mat = deepcopy(base_archive)
        h_rec = arch_mat["cases"]["hot_mode"]
        h_rec["spec"]["upstream_artifacts"][0]["sha256"] = info["sha256"]
        attach_evidence_v2(h_rec["spec"], h_rec["result"])
        p_mat = folder / "mat_l2_backend.json"
        p_mat.write_text(json.dumps(arch_mat), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "commercial|l2_lumerical_native"):
            open_source_paired_report(p_mat)

        # 3) Offline archive explicitly declaring commercial_dependency=True or calibration_mode=licensed must fail!
        for tag, overrides in (
            ("arch_comm_dep", {"commercial_dependency": True}),
            ("arch_lic_mode", {"calibration_mode": CALIBRATION_MODE_LICENSED}),
        ):
            with self.subTest(case=tag):
                arch = dict(base_archive, **overrides)
                p = folder / f"{tag}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Contradictory archive"):
                    open_source_paired_report(p)

        # 4) Offline archive containing a record marked licensed_lumerical_l2 / lumerical must fail!
        arch_mix = deepcopy(base_archive)
        arch_mix["cases"]["waveguide"]["reference_source"] = LICENSED
        p_mix = folder / "mixed_record_lic.json"
        p_mix.write_text(json.dumps(arch_mix), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-open|licensed_lumerical_l2|contradicts"):
            open_source_paired_report(p_mix)

    def test_h4_upstream_mode_plane_tampering_and_true_mmi_monitor_planes(self):
        from photonpilot_worker.engines import FDTDSolverAdapter, ModeEMESolverAdapter, ModeVarFDTDSolverAdapter
        from test_v261_native_regressions import StrictV261Host, _make_api

        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "h4_check"
        run_suite(folder)
        ref_path = folder / "reference.json"
        base_archive = json.loads(ref_path.read_text(encoding="utf-8"))
        sp_file = next(folder.glob("*.sparam"))
        sp_orig = sp_file.read_text(encoding="utf-8")

        # 1) Tampering upstream .sparam to TM1 / mode 2 OR shifting P2 reference plane to 99 um MUST be rejected!
        tm1_text = (
            sp_orig.replace('"TE0",1', '"TM1",2')
            .replace(',1,"transmission"', ',2,"transmission"')
            .replace("p1:1,p2:1,p3:1", "p1:2,p2:2,p3:2")
        )
        plane99_text = sp_orig.replace("p2:0", "p2:99")
        for tag, mutated, err_pat in (
            ("tm1_mode2", tm1_text, "mode mismatch|polarization mismatch"),
            ("plane_99um", plane99_text, "reference_planes_um"),
        ):
            with self.subTest(case=tag):
                raw_b = mutated.encode("utf-8")
                new_sha = sha256(raw_b).hexdigest()
                (folder / f"{new_sha}.sparam").write_bytes(raw_b)
                arch = deepcopy(base_archive)
                c_rec = arch["cases"]["circuit"]
                c_rec["spec"]["upstream_artifacts"][0]["sha256"] = new_sha
                attach_evidence_v2(c_rec["spec"], c_rec["result"])
                p = folder / f"{tag}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, err_pat):
                    paired_report(p)

        # 2) Verify 32.5 um MMI actual native monitor/port coordinates match build_pairing_contract() per engine,
        #    and cross-engine un-deembedded planes (FDTD 2.0 um vs varFDTD p1=2.3 um vs EME 4.0 um) reject pairing!
        mmi_fdtd_spec = case_spec(next(c for c in SUITE if c.name == "mmi_1x2_fdtd"), licensed=True)
        mmi_var_spec = case_spec(next(c for c in SUITE if c.name == "planar"), licensed=True)
        mmi_eme_spec = case_spec(next(c for c in SUITE if c.name == "mmi_1x2_mode_eme"), licensed=True)
        for spec_obj in (mmi_fdtd_spec, mmi_var_spec, mmi_eme_spec):
            spec_obj["wavelength_nm"] = {"start": 1545.0, "stop": 1555.0, "points": 3}

        StrictV261Host._run_snapshots.clear()
        FDTDSolverAdapter(api=_make_api(status_code=2.0, p0_log="Auto Shutoff: 1.0e-06\n")).run(
            mmi_fdtd_spec, work_dir=self.root / "h4_fdtd"
        )
        fdtd_snap = StrictV261Host._run_snapshots[-1]
        fdtd_c = build_pairing_contract(mmi_fdtd_spec)["reference_planes"]
        self.assertEqual(fdtd_c["port_offset_from_body_um"], {"p1": 2.0, "p2": 2.0, "p3": 2.0})
        self.assertAlmostEqual(float(fdtd_snap[("FDTD::ports::p1", "x")]) * 1e6, fdtd_c["port_x_um"]["p1"], places=9)
        self.assertAlmostEqual(float(fdtd_snap[("FDTD::ports::p2", "x")]) * 1e6, fdtd_c["port_x_um"]["p2"], places=9)

        StrictV261Host._run_snapshots.clear()
        ModeVarFDTDSolverAdapter(api=_make_api(status_code=2.0, p0_log="Auto Shutoff: 1.0e-06\n")).run(
            mmi_var_spec, work_dir=self.root / "h4_var"
        )
        var_snap = StrictV261Host._run_snapshots[-1]
        var_c = build_pairing_contract(mmi_var_spec)["reference_planes"]
        self.assertEqual(var_c["port_offset_from_body_um"], {"p1": 2.3, "p2": 2.0, "p3": 2.0})
        self.assertAlmostEqual(float(var_snap[("exp_p1", "x")]) * 1e6, var_c["port_x_um"]["p1"], places=9)
        self.assertAlmostEqual(float(var_snap[("exp_p2", "x")]) * 1e6, var_c["port_x_um"]["p2"], places=9)

        StrictV261Host._run_snapshots.clear()
        ModeEMESolverAdapter(api=_make_api()).run(mmi_eme_spec, work_dir=self.root / "h4_eme")
        eme_snap = StrictV261Host._run_snapshots[-1]
        eme_c = build_pairing_contract(mmi_eme_spec)["reference_planes"]
        self.assertEqual(eme_c["port_offset_from_body_um"], {"p1": 4.0, "p2": 4.0, "p3": 4.0})
        self.assertAlmostEqual(float(eme_snap[("EME", "x min")]) * 1e6, eme_c["port_x_um"]["p1"], places=9)

        # Cross-plane pairing (FDTD vs varFDTD or FDTD vs EME) MUST fail closed on reference_planes!
        fdtd_ref = offline_run(case_spec(next(c for c in SUITE if c.name == "mmi_1x2_fdtd"), mesh=2))
        var_cand_spec = case_spec(next(c for c in SUITE if c.name == "planar"))
        var_cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        var_cand = offline_run(var_cand_spec)
        with self.assertRaisesRegex(ValueError, "Pairing contract mismatch.*reference_planes"):
            compare(var_cand, fdtd_ref, OFFLINE)

    def test_h5_physical_boundary_condition_metal_vs_pml_rejected(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        mmi_case = next(c for c in SUITE if c.name == "mmi_1x2_fdtd")
        ref_spec = case_spec(mmi_case, mesh=2)
        ref_spec["solver_settings"]["boundary_condition"] = "Metal"
        ref = offline_run(ref_spec)

        cand_spec = case_spec(mmi_case, mesh=3)
        cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        cand_spec["solver_settings"]["boundary_condition"] = "PML"
        cand = offline_run(cand_spec)

        self.assertNotEqual(fingerprint(cand["spec"]), fingerprint(ref["spec"]))
        with self.assertRaisesRegex(ValueError, "Pairing contract mismatch.*boundary_condition"):
            compare(cand, ref, OFFLINE)

        # Same physical BC (explicit PML vs omitted default PML) with different mesh_accuracy (2 vs 3) MUST pair!
        ref_pml = offline_run(case_spec(mmi_case, mesh=2))
        self.assertEqual(fingerprint(cand["spec"]), fingerprint(ref_pml["spec"]))
        pair = compare(cand, ref_pml, OFFLINE)
        self.assertEqual(pair["pairing_contract"]["boundary_condition"], "PML")

    def test_m1_tampered_or_non_numerical_outer_numerical_settings_rejected(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        mmi_case = next(c for c in SUITE if c.name == "mmi_1x2_fdtd")
        ref = offline_run(case_spec(mmi_case, mesh=2))
        cand_spec = case_spec(mmi_case, mesh=2)
        cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        cand = offline_run(cand_spec)

        # Tampering outer mesh_accuracy from 2 to 99 must fail closed.
        bad_mesh = deepcopy(ref)
        bad_mesh["numerical_settings"]["mesh_accuracy"] = 99
        with self.assertRaisesRegex(ValueError, "numerical_settings inconsistent"):
            compare(cand, bad_mesh, OFFLINE)

        # Smuggling physical fields (polarization, signal_ports) into outer numerical_settings must fail closed.
        smuggled = deepcopy(ref)
        smuggled["numerical_settings"]["polarization"] = "TM1"
        smuggled["numerical_settings"]["signal_ports"] = ["p9"]
        with self.assertRaisesRegex(ValueError, "Non-numerical field"):
            compare(cand, smuggled, OFFLINE)

    def test_m2_metric_level_rejection_rate_isolated_from_group_denominator(self):
        # Exact Devin scenario: under (interconnect_circuit, soi_220nm),
        # unique insertion_loss_db case succeeds (0% rejected) while unique IL_max_db case fails (100% rejected);
        # group-level rejection_rate is 50%.
        pairs = {
            "circuit_il": dict(
                device_pack="interconnect_circuit",
                stack_id="soi_220nm",
                errors=[_error_row("baseline", "nominal", "insertion_loss_db", 0.25, 0.25)],
            ),
        }
        rejected = {
            "circuit_il_max_conflict": dict(
                device_pack="interconnect_circuit",
                stack_id="soi_220nm",
                metrics=["IL_max_db"],
                reason="Conflicting circuit excitation ports across goals",
            ),
        }
        summary = summarize_pairs(pairs, rejected)
        by_m = {(r["device_pack"], r["stack_id"], r["metric"]): r for r in summary["by_pack_stack_metric"]}
        by_g = {(r["device_pack"], r["stack_id"]): r for r in summary["by_pack_stack"]}

        il_row = by_m[("interconnect_circuit", "soi_220nm", "insertion_loss_db")]
        self.assertEqual(il_row["count"], 1)
        self.assertEqual(il_row["rejection_rate"], 0.0)

        il_max_row = by_m[("interconnect_circuit", "soi_220nm", "IL_max_db")]
        self.assertEqual(il_max_row["count"], 0)
        self.assertIsNone(il_max_row["median_abs_err"])
        self.assertEqual(il_max_row["rejection_rate"], 1.0)

        grp_row = by_g[("interconnect_circuit", "soi_220nm")]
        self.assertEqual(grp_row["paired_cases"], 1)
        self.assertEqual(grp_row["rejected_cases"], 1)
        self.assertAlmostEqual(grp_row["rejection_rate"], 0.5, places=12)

    def test_m3_allow_case_rejections_handles_missing_artifact_file(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "m3_missing"
        run_suite(folder)
        ref_path = folder / "reference.json"
        # Remove the upstream .sparam file while keeping waveguide (and other cases) intact.
        next(folder.glob("*.sparam")).unlink()

        # Default strict mode MUST still fail closed with FileNotFoundError.
        with self.assertRaises(FileNotFoundError):
            paired_report(ref_path)

        # allow_case_rejections=True records circuit as rejected and still summarizes the 10 valid cases.
        report = paired_report(ref_path, allow_case_rejections=True)
        self.assertIn("circuit", report["rejected_cases"])
        self.assertIn("FileNotFoundError", report["rejected_cases"]["circuit"]["reason"])
        self.assertEqual(report["rejected_cases"]["circuit"]["metrics"], ["insertion_loss_db"])
        self.assertEqual(report["summary"]["overall"]["paired_cases"], 10)
        self.assertEqual(report["summary"]["overall"]["rejected_cases"], 1)
        by_m = {(r["device_pack"], r["stack_id"], r["metric"]): r for r in report["summary"]["by_pack_stack_metric"]}
        self.assertEqual(by_m[("interconnect_circuit", "soi_220nm", "insertion_loss_db")]["rejection_rate"], 1.0)
        self.assertEqual(by_m[("strip_waveguide", "soi_220nm", "neff")]["rejection_rate"], 0.0)

    def test_l1_contract_bool_mode_order_and_builder_id_tampering_rejected(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        mmi_case = next(c for c in SUITE if c.name == "mmi_2x2_fdtd")
        ref = offline_run(case_spec(mmi_case, mesh=2))
        cand_spec = case_spec(mmi_case, mesh=2)
        cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        cand = offline_run(cand_spec)

        # JSON true (Python bool True) masquerading as mode_order=1 MUST fail closed!
        bool_ref = deepcopy(ref)
        bool_ref["pairing_contract"]["mode_order"] = True
        with self.assertRaisesRegex(ValueError, "type error.*mode_order"):
            compare(cand, bool_ref, OFFLINE)

        # Mutating builder_id inside pairing_contract from mmi_2x2 to mmi_1x2 MUST fail closed!
        builder_ref = deepcopy(ref)
        builder_ref["pairing_contract"]["builder_id"] = "mmi_1x2"
        with self.assertRaisesRegex(ValueError, "Pairing contract mismatch.*builder_id"):
            compare(cand, builder_ref, OFFLINE)

    def test_r2_h1_missing_s11_keeps_il_valid_and_rejects_rl_and_xt_goals(self):
        from photonpilot_worker.engines import write_sparam

        wls = (1545.0, 1547.5, 1550.0, 1552.5, 1555.0)
        sp_no_s11 = self.root / "mmi_no_s11.sparam"
        write_sparam(
            sp_no_s11,
            [
                {
                    "candidate_id": "baseline",
                    "corner_id": "nominal",
                    "wavelength_nm": wl,
                    "port_in": "p1",
                    "outputs": {"p2": [0.68, 0.0], "p3": [0.68, 0.0]},
                }
                for wl in wls
            ],
            ports=["p1", "p2", "p3"],
        )
        sp_sha = sha256(sp_no_s11.read_bytes()).hexdigest()
        circuit_case = next(c for c in SUITE if c.name == "circuit")

        # 1) Transmission-only IL goal succeeds cleanly without fabricating p1/RL/XT.
        il_spec = case_spec(circuit_case)
        il_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
        il_rec = offline_run(il_spec, upstream_files={"mmi_1x2_mode_eme": sp_no_s11})
        metrics = il_rec["result"]["candidate_results"][0]["metrics_map"]
        self.assertLess(metrics["insertion_loss_db"], 0.6)
        self.assertNotIn("return_loss_min_db", metrics)
        self.assertNotIn("crosstalk_max_db", metrics)
        for sample in il_rec["result"]["s_matrix"]:
            self.assertNotIn("p1", sample["outputs"])

        # 2) Goals requiring RL (>= 80 dB) or XT (<= -80 dB) MUST fail closed (never flip to 120 / -120 dB pass).
        for metric, comp, thr in (
            ("return_loss_min_db", "gte", 80.0),
            ("return_loss_db", "gte", 80.0),
            ("crosstalk_max_db", "lte", -80.0),
            ("crosstalk_db", "lte", -80.0),
        ):
            with self.subTest(metric=metric):
                bad_spec = deepcopy(il_spec)
                bad_spec["goals_v2"] = [dict(id="g_bad", metric=metric, comparator=comp, threshold=thr)]
                with self.assertRaisesRegex(ValueError, "not produced by engine 'interconnect'"):
                    offline_run(bad_spec, upstream_files={"mmi_1x2_mode_eme": sp_no_s11})

    def test_r2_h2_explicit_port_mappings_cannot_relabel_interconnect_te0_as_tm1(self):
        from photonpilot_worker.engines import InterconnectSolverAdapter, write_sparam
        from test_v261_native_regressions import _make_api

        wls = (1545.0, 1547.5, 1550.0, 1552.5, 1555.0)
        sp = self.root / "tm1_mmi.sparam"
        write_sparam(
            sp,
            [
                {
                    "candidate_id": "baseline",
                    "corner_id": "nominal",
                    "wavelength_nm": wl,
                    "port_in": "p1",
                    "outputs": {"p1": [0.01, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]},
                }
                for wl in wls
            ],
            ports=["p1", "p2", "p3"],
            mode_indices={"p1": 2, "p2": 2, "p3": 2},
            mode_labels={"p1": "TM1", "p2": "TM1", "p3": "TM1"},
        )
        sp_sha = sha256(sp.read_bytes()).hexdigest()
        circuit_case = next(c for c in SUITE if c.name == "circuit")
        port_mappings = [
            {"port_id": p, "monitor_object": f"ONA_1::{p}", "result_dataset": "S", "mode_index": 2}
            for p in ("p1", "p2", "p3")
        ]

        # Both offline, native, and build_pairing_contract MUST reject mode_index=2 / TM1 relabeling!
        off_spec = case_spec(circuit_case)
        off_spec["port_mappings"] = port_mappings
        off_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
        with self.assertRaisesRegex(ValueError, "fundamental TE0|mode_index=1"):
            offline_run(off_spec, upstream_files={"mmi_1x2_mode_eme": sp})

        nat_spec = case_spec(circuit_case, licensed=True)
        nat_spec["port_mappings"] = port_mappings
        nat_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
        ona_tr = {"wavelength_nm": list(wls), "TE0 transmission": [0.95 + 0j] * len(wls)}
        with self.assertRaisesRegex(ValueError, "fundamental TE0|mode_index=1"):
            InterconnectSolverAdapter(api=_make_api(icp_tr=ona_tr)).run(
                nat_spec, work_dir=self.root / "nat_tm1", upstream_files={"mmi_1x2_mode_eme": sp}
            )
        with self.assertRaisesRegex(ValueError, "fundamental TE0|mode_index=1"):
            build_pairing_contract(nat_spec, upstream_files={"mmi_1x2_mode_eme": sp})

    def test_r2_h3_duplicate_sparam_headers_rejected(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "r2_h3"
        run_suite(folder)
        ref_path = folder / "reference.json"
        base_archive = json.loads(ref_path.read_text(encoding="utf-8"))
        sp_orig = next(folder.glob("*.sparam")).read_text(encoding="utf-8")

        for tag, prefix_line in (
            ("dup_backend_id", "# backend_id: l2_lumerical_native\n"),
            ("dup_ref_planes", "# reference_planes_um: p1:0,p2:99,p3:0\n"),
            ("dup_mode_indices", "# mode_indices: p1:2,p2:2,p3:2\n"),
        ):
            with self.subTest(case=tag):
                mutated = prefix_line + sp_orig
                with self.assertRaisesRegex(ValueError, "Duplicate .sparam metadata header"):
                    parse_sparam(mutated)
                raw_b = mutated.encode("utf-8")
                new_sha = sha256(raw_b).hexdigest()
                (folder / f"{new_sha}.sparam").write_bytes(raw_b)
                arch = deepcopy(base_archive)
                c_rec = arch["cases"]["circuit"]
                c_rec["spec"]["upstream_artifacts"][0]["sha256"] = new_sha
                attach_evidence_v2(c_rec["spec"], c_rec["result"])
                p = folder / f"{tag}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Duplicate .sparam metadata header"):
                    open_source_paired_report(p)

    def test_r2_h4_open_source_checks_consistent_on_archive_root_and_direct_compare(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "r2_h4"
        run_suite(folder)
        ref_path = folder / "reference.json"
        base_archive = json.loads(ref_path.read_text(encoding="utf-8"))

        # 1) Top-level archive commercial markers MUST be rejected by open_source_paired_report.
        for tag, extra in (
            ("root_backend", {"backend_id": "l2_lumerical_native"}),
            ("root_tier", {"fidelity_tier": L2}),
            ("root_exec_mode", {"execution_mode": "lumerical"}),
        ):
            with self.subTest(case=tag):
                arch = dict(base_archive, **extra)
                p = folder / f"{tag}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "commercial|l2_lumerical_native|lumerical"):
                    open_source_paired_report(p)

        # 2) Direct compare(..., require_open_source=True, upstream_files=...) MUST reject commercial single-header .sparam!
        sp_orig = next(folder.glob("*.sparam")).read_text(encoding="utf-8")
        comm_sp_text = "\n".join(
            ln for ln in sp_orig.splitlines()
            if not ln.startswith("# provenance:") and not ln.startswith("# fidelity_tier:")
        ).replace("backend_id: l0_analytic", "backend_id: l2_lumerical_native") + "\n"
        comm_bytes = comm_sp_text.encode("utf-8")
        comm_sha = sha256(comm_bytes).hexdigest()
        comm_sp = folder / f"{comm_sha}.sparam"
        comm_sp.write_bytes(comm_bytes)

        circuit_case = next(c for c in SUITE if c.name == "circuit")
        ref_spec = case_spec(circuit_case)
        ref_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=comm_sha)]
        ref_rec = offline_run(ref_spec, upstream_files={"mmi_1x2_mode_eme": comm_sp})
        cand_spec = deepcopy(ref_spec)
        cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        cand_rec = offline_run(cand_spec, upstream_files={"mmi_1x2_mode_eme": comm_sp})

        with self.assertRaisesRegex(ValueError, "commercial|l2_lumerical_native"):
            compare(
                cand_rec,
                ref_rec,
                OFFLINE,
                upstream_files={"mmi_1x2_mode_eme": comm_sp},
                require_open_source=True,
            )

    def test_r2_h5_mmi_reference_planes_unit_normalization_and_multitrial_sweep(self):
        # 1) 32.5 um vs 32500 nm MUST produce identical normalized reference planes (-18.25 / +18.25 um, never -16252 um).
        mmi_case = next(c for c in SUITE if c.name == "mmi_1x2_fdtd")
        spec_um = case_spec(mmi_case, mesh=2)
        spec_nm = deepcopy(spec_um)
        spec_nm["parameters"][0]["unit"] = "nm"
        spec_nm["parameters"][0]["bounds"] = [b * 1000.0 for b in spec_nm["parameters"][0]["bounds"]]
        spec_nm["candidates"][0]["values"]["mmi_length"] = 32500.0

        rec_um = offline_run(spec_um)
        rec_nm = offline_run(spec_nm)
        rp_um = rec_um["pairing_contract"]["reference_planes"]
        rp_nm = rec_nm["pairing_contract"]["reference_planes"]
        self.assertEqual(rp_um, rp_nm)
        self.assertAlmostEqual(rp_nm["port_x_um"]["p1"], -18.25, places=9)
        self.assertAlmostEqual(rp_nm["port_x_um"]["p2"], 18.25, places=9)
        self.assertAlmostEqual(
            rec_um["result"]["candidate_results"][0]["metrics_map"]["IL_max_db"],
            rec_nm["result"]["candidate_results"][0]["metrics_map"]["IL_max_db"],
            places=6,
        )

        # 2) Multi-trial sweep 32.5 -> 24 um across FDTD, varFDTD, EME records exact per-trial coordinates for BOTH trials.
        for case_name, expected_c2_p1 in (
            ("mmi_1x2_fdtd", -14.0),
            ("planar", -14.3),
            ("mmi_1x2_mode_eme", -16.0),
        ):
            with self.subTest(case=case_name):
                sweep_spec = case_spec(next(c for c in SUITE if c.name == case_name))
                sweep_spec["candidates"] = [
                    {"id": "c32", "values": {"mmi_length": 32.5}},
                    {"id": "c24", "values": {"mmi_length": 24.0}},
                ]
                sweep_spec["max_trials"] = 2
                rp = build_pairing_contract(sweep_spec)["reference_planes"]
                self.assertNotIn("port_x_um", rp)
                self.assertAlmostEqual(rp["trial_planes_um"]["c32"]["nominal"]["mmi_length_um"], 32.5, places=9)
                self.assertAlmostEqual(rp["trial_planes_um"]["c24"]["nominal"]["mmi_length_um"], 24.0, places=9)
                self.assertAlmostEqual(rp["trial_planes_um"]["c24"]["nominal"]["port_x_um"]["p1"], expected_c2_p1, places=9)

    def test_r2_m6_allow_case_rejections_handles_missing_upstream_role_or_asset_id(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "r2_m6"
        run_suite(folder)
        ref_path = folder / "reference.json"
        base_archive = json.loads(ref_path.read_text(encoding="utf-8"))

        for missing_key in ("role", "asset_id"):
            with self.subTest(missing_key=missing_key):
                arch = deepcopy(base_archive)
                # Keep waveguide + circuit only to verify waveguide stats survive while malformed circuit is rejected.
                arch["cases"] = {
                    "waveguide": arch["cases"]["waveguide"],
                    "circuit": arch["cases"]["circuit"],
                }
                del arch["cases"]["circuit"]["spec"]["upstream_artifacts"][0][missing_key]
                p = folder / f"missing_{missing_key}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")

                # Strict default mode raises ValueError (no raw KeyError).
                with self.assertRaisesRegex(ValueError, missing_key):
                    paired_report(p)

                # Partial rejection mode preserves valid waveguide stats and records circuit rejection cleanly.
                report = paired_report(p, allow_case_rejections=True)
                self.assertIn("waveguide", report["pairs"])
                self.assertIn("circuit", report["rejected_cases"])
                self.assertEqual(report["summary"]["overall"]["paired_cases"], 1)
                self.assertEqual(report["summary"]["overall"]["rejected_cases"], 1)
                by_m = {(r["device_pack"], r["stack_id"], r["metric"]): r for r in report["summary"]["by_pack_stack_metric"]}
                self.assertEqual(by_m[("strip_waveguide", "soi_220nm", "neff")]["rejection_rate"], 0.0)
                self.assertEqual(by_m[("interconnect_circuit", "soi_220nm", "insertion_loss_db")]["rejection_rate"], 1.0)

    def test_r3_h1_native_ona_rejects_tm1_and_irrelevant_attributes_without_fallback(self):
        from photonpilot_worker.engines import InterconnectSolverAdapter, write_sparam
        from test_v261_native_regressions import _make_api

        wls = (1545.0, 1547.5, 1550.0, 1552.5, 1555.0)
        sp = self.root / "r3_h1.sparam"
        write_sparam(
            sp,
            [
                {
                    "candidate_id": "baseline",
                    "corner_id": "nominal",
                    "wavelength_nm": wl,
                    "port_in": "p1",
                    "outputs": {"p1": [0.01, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]},
                }
                for wl in wls
            ],
            ports=["p1", "p2", "p3"],
        )
        sp_sha = sha256(sp.read_bytes()).hexdigest()
        nat_spec = case_spec(next(c for c in SUITE if c.name == "circuit"), licensed=True)
        nat_spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]

        for tag, bad_tr, err_pat in (
            (
                "tm1_attr",
                {
                    "wavelength_nm": list(wls),
                    "TM1 transmission": [0.95 + 0j] * len(wls),
                    "Lumerical_dataset": {"attributes": ["TM1 transmission"]},
                },
                "non-TE0|TM1",
            ),
            (
                "irrelevant_attr",
                {
                    "wavelength_nm": list(wls),
                    "irrelevant": [0.95 + 0j] * len(wls),
                    "Lumerical_dataset": {"attributes": ["irrelevant"]},
                },
                "missing verified TE0/TE transmission",
            ),
        ):
            with self.subTest(case=tag), self.assertRaisesRegex(ValueError, err_pat):
                InterconnectSolverAdapter(api=_make_api(icp_tr=bad_tr)).run(
                    nat_spec, work_dir=self.root / f"r3_h1_{tag}", upstream_files={"mmi_1x2_mode_eme": sp}
                )

    def test_r4_h1_native_ona_checks_consistency_across_coexisting_transmission_attrs(self):
        from photonpilot_worker.engines import InterconnectSolverAdapter, write_sparam
        from test_v261_native_regressions import _make_api

        wls = (1545.0, 1550.0, 1555.0)
        sp = self.root / "r4_h1.sparam"
        write_sparam(
            sp,
            [
                {
                    "candidate_id": "baseline",
                    "corner_id": "nominal",
                    "wavelength_nm": wl,
                    "port_in": "p1",
                    "outputs": {"p1": [0.01, 0.0], "p2": [0.68, 0.0], "p3": [0.68, 0.0]},
                }
                for wl in wls
            ],
            ports=["p1", "p2", "p3"],
        )
        sp_sha = sha256(sp.read_bytes()).hexdigest()

        def _circuit_spec(band_nm=None):
            spec = case_spec(next(c for c in SUITE if c.name == "circuit"), licensed=True)
            spec["wavelength_nm"] = dict(start=1545.0, stop=1555.0, points=3)
            spec["upstream_artifacts"] = [dict(role="sparam_compact_model", asset_id="mmi_1x2_mode_eme", sha256=sp_sha)]
            goal = dict(id="il_goal", metric="IL_max_db", threshold=3.0, comparator="lte")
            if band_nm is not None:
                goal["band_nm"] = list(band_nm)
            spec["goals_v2"] = [goal]
            return spec

        # 1) Consistent TE0 transmission and generic transmission coexist -> passes with 20 dB IL.
        consistent_tr = {
            "wavelength_nm": list(wls),
            "TE0 transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
            "transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
            "Lumerical_dataset": {"attributes": ["transmission", "TE0 transmission"]},
        }
        res_full = InterconnectSolverAdapter(api=_make_api(icp_tr=consistent_tr)).run(
            _circuit_spec(), work_dir=self.root / "r4_h1_ok_full", upstream_files={"mmi_1x2_mode_eme": sp}
        )
        self.assertAlmostEqual(res_full["candidate_results"][0]["metrics_map"]["IL_max_db"], 20.0, places=5)
        self.assertFalse(res_full["candidate_results"][0]["goal_verdicts"]["il_goal"])
        res_band = InterconnectSolverAdapter(api=_make_api(icp_tr=consistent_tr)).run(
            _circuit_spec(band_nm=[1550.0, 1555.0]),
            work_dir=self.root / "r4_h1_ok_band",
            upstream_files={"mmi_1x2_mode_eme": sp},
        )
        self.assertAlmostEqual(res_band["candidate_results"][0]["metrics_map"]["IL_max_db"], 20.0, places=5)
        self.assertFalse(res_band["candidate_results"][0]["goal_verdicts"]["il_goal"])

        # 2) Conflicting TE0 transmission (20 dB) vs generic transmission (0.45 dB) -> fails closed full-band and sub-band.
        conflict_generic = {
            "wavelength_nm": list(wls),
            "TE0 transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
            "transmission": [0.95 + 0j, 0.95 + 0j, 0.95 + 0j],
            "Lumerical_dataset": {"attributes": ["transmission", "TE0 transmission"]},
        }
        for tag, band in (("full", None), ("subband", [1550.0, 1555.0])):
            with self.subTest(case=f"conflict_generic_{tag}"), self.assertRaisesRegex(
                ValueError, "Conflicting INTERCONNECT ONA transmission attributes"
            ):
                InterconnectSolverAdapter(api=_make_api(icp_tr=conflict_generic)).run(
                    _circuit_spec(band_nm=band),
                    work_dir=self.root / f"r4_h1_cg_{tag}",
                    upstream_files={"mmi_1x2_mode_eme": sp},
                )

        # 3) Conflicting TE0 transmission vs TE transmission -> fails closed.
        conflict_te = {
            "wavelength_nm": list(wls),
            "TE0 transmission": [0.95 + 0j, 0.1 + 0j, 0.1 + 0j],
            "TE transmission": [0.95 + 0j, 0.95 + 0j, 0.95 + 0j],
            "Lumerical_dataset": {"attributes": ["TE0 transmission", "TE transmission"]},
        }
        with self.assertRaisesRegex(ValueError, "Conflicting INTERCONNECT ONA transmission attributes"):
            InterconnectSolverAdapter(api=_make_api(icp_tr=conflict_te)).run(
                _circuit_spec(), work_dir=self.root / "r4_h1_cte", upstream_files={"mmi_1x2_mode_eme": sp}
            )

    def test_r3_h2_require_open_source_rejects_candidate_commercial_markers(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        ref_spec = waveguide()
        ref = offline_run(ref_spec)
        cand_spec = deepcopy(ref_spec)
        cand_spec.update(fidelity_tier=L1, solver_backend="l1_scipy_fdms", max_cost_units=10)
        cand = offline_run(cand_spec)

        # Clean open-source compare passes.
        ok = compare(cand, ref, OFFLINE, require_open_source=True)
        self.assertIs(ok["commercial_dependency"], False)

        # 1) Candidate commercial_dependency=True must fail.
        c1 = deepcopy(cand)
        c1["commercial_dependency"] = True
        with self.assertRaisesRegex(ValueError, "commercial_dependency"):
            compare(c1, ref, OFFLINE, require_open_source=True)

        # 2) Candidate reference_source=licensed_lumerical_l2 must fail.
        c2 = deepcopy(cand)
        c2["reference_source"] = LICENSED
        with self.assertRaisesRegex(ValueError, "reference_source|licensed_lumerical_l2"):
            compare(c2, ref, OFFLINE, require_open_source=True)

        # 3) Candidate result.solver_adapter=mode_fde_lumerical (even re-signed) must fail.
        c3 = deepcopy(cand)
        c3["result"]["solver_adapter"] = "mode_fde_lumerical"
        attach_evidence_v2(c3["spec"], c3["result"])
        with self.assertRaisesRegex(ValueError, "solver_adapter|lumerical"):
            compare(c3, ref, OFFLINE, require_open_source=True)

    def test_r3_m3_colon_candidate_and_corner_ids_do_not_collide_in_trial_planes(self):
        mmi_case = next(c for c in SUITE if c.name == "mmi_1x2_fdtd")
        spec = case_spec(mmi_case, mesh=2)
        spec["candidates"] = [
            {"id": "a", "values": {"mmi_length": 32.5}},
            {"id": "a:b", "values": {"mmi_length": 24.0}},
        ]
        spec["corners"] = [
            {"id": "nominal", "offsets": {}},
            {"id": "b:nominal", "offsets": {"mmi_length": 0.5}},
        ]
        spec["max_trials"] = 4
        spec["max_cost_units"] = 4

        rec = offline_run(spec)
        tp = rec["pairing_contract"]["reference_planes"]["trial_planes_um"]
        self.assertEqual(set(tp.keys()), {"a", "a:b"})
        self.assertEqual(set(tp["a"].keys()), {"nominal", "b:nominal"})
        self.assertEqual(set(tp["a:b"].keys()), {"nominal", "b:nominal"})
        # (a, b:nominal) has mmi_length=33.0 -> p1 at -18.5 um; (a:b, nominal) has mmi_length=24.0 -> p1 at -14.0 um.
        self.assertAlmostEqual(tp["a"]["b:nominal"]["mmi_length_um"], 33.0, places=9)
        self.assertAlmostEqual(tp["a"]["b:nominal"]["port_x_um"]["p1"], -18.5, places=9)
        self.assertAlmostEqual(tp["a:b"]["nominal"]["mmi_length_um"], 24.0, places=9)
        self.assertAlmostEqual(tp["a:b"]["nominal"]["port_x_um"]["p1"], -14.0, places=9)
        # measurements() validates the full 4-trial plane set cleanly.
        vals, _ = measurements(rec, "L0_analytic")
        self.assertEqual(len(vals), 4)

    def test_r3_m4_allow_case_rejections_handles_non_dict_spec_and_missing_result(self):
        try:
            deps()
        except DependencyMissing:
            self.skipTest("requires physics extras")

        folder = self.root / "r3_m4"
        run_suite(folder)
        ref_path = folder / "reference.json"
        base_archive = json.loads(ref_path.read_text(encoding="utf-8"))
        good_wg = base_archive["cases"]["waveguide"]

        for tag, bad_case in (
            ("spec_list", {"spec": [1], "result": {}, "elapsed_s": 0.1}),
            ("missing_result", {"spec": deepcopy(good_wg["spec"]), "elapsed_s": 0.1}),
        ):
            with self.subTest(case=tag):
                arch = deepcopy(base_archive)
                arch["cases"] = {"waveguide": deepcopy(good_wg), "bad_case": bad_case}
                p = folder / f"{tag}.json"
                p.write_text(json.dumps(arch), encoding="utf-8")

                # Strict default mode fails closed with ValueError (no AttributeError/KeyError).
                with self.assertRaisesRegex(ValueError, "spec|result"):
                    paired_report(p)

                # Partial rejection mode keeps valid waveguide stats and records malformed case as rejected.
                report = paired_report(p, allow_case_rejections=True)
                self.assertIn("waveguide", report["pairs"])
                self.assertIn("bad_case", report["rejected_cases"])
                self.assertEqual(report["summary"]["overall"]["paired_cases"], 1)
                self.assertEqual(report["summary"]["overall"]["rejected_cases"], 1)
                by_m = {(r["device_pack"], r["stack_id"], r["metric"]): r for r in report["summary"]["by_pack_stack_metric"]}
                self.assertEqual(by_m[("strip_waveguide", "soi_220nm", "neff")]["count"], 1)

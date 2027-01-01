from contextlib import redirect_stderr
from copy import deepcopy
from importlib.util import find_spec
import io
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from benchmarks.photonbench_mini.l2_reference import (
    L1, OFFLINE, build_pairing_contract, calibration_metadata, compare, extract_numerical_settings,
    measurements, offline_run, paired_report,
)
from benchmarks.photonbench_mini.m6_workstation import SUITE, case_spec
from photonpilot_worker.engines import femwell_solver as fem
from photonpilot_worker.guardrails import CATALOG, preflight_guardrails
from photonpilot_worker.open_source_worker import OpenSourceWorker, probe_open_source_capabilities
from photonpilot_worker.physics_gates_v2 import attach_evidence_v2, validate_result_v2
from photonpilot_worker.solvers import select
from photonpilot_worker.solvers.l1_fdms import DependencyMissing
from photonpilot_worker.worker import Worker, femwell_environment, femwell_missing


def strip():
    spec = case_spec(next(c for c in SUITE if c.name == "waveguide"))
    return dict(spec, solver_backend="l1_femwell", fidelity_tier=L1, max_cost_units=10)


class Contract(unittest.TestCase):
    def test_uninstalled_backend(self):
        if find_spec("femwell") is not None or sys.platform != "linux":
            self.skipTest("requires a Linux environment without the extra")
        self.assertNotIn("l1_femwell", probe_open_source_capabilities(implemented_backends=("l1_femwell",))["backends"])
        with self.assertRaisesRegex(DependencyMissing, "dependency_missing"):
            select(strip()).run(strip())

    def test_scope_and_settings(self):
        s = strip()
        self.assertEqual(preflight_guardrails(s)["backend_id"], "l1_femwell")
        for change in (dict(engine="mode_eme"), dict(device_pack="rib_waveguide"),
                       dict(solver_backend="l1_pymeep"), dict(fidelity_tier="L0_analytic"),
                       dict(execution_mode="lumerical"),
                       *(dict(project_source=dict(s["project_source"], **v)) for v in (
                           dict(builder_id="rib"), dict(stack_id="sin_400nm"), dict(stack_id="custom")))):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                select(dict(s, **change))
        for k in (dict(mesh_nm=1), dict(boundary_um=8), dict(boundary_condition="PML"),
                  dict(num_modes=1), dict(thermal_margin_um=10)):
            bad = dict(s, solver_settings=k)
            self.assertEqual(preflight_guardrails(bad)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
            with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                select(bad).run(bad)

    def test_no_fallback(self):
        s = strip()
        with patch.object(sys, "platform", "linux"), patch.object(fem, "version", return_value="bad"), \
                patch.object(fem.platform, "release", return_value="linux"):
            with self.assertRaises(DependencyMissing):
                select(s).run(s)
        with patch.object(sys, "platform", "win32"):
            with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                select(s).run(s)
        with patch.object(fem.platform, "release", return_value="4.4.0-19041-Microsoft"):
            with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                select(s).run(s)
        with patch("subprocess.run", return_value=Mock(returncode=-11)):
            self.assertEqual(femwell_missing(), ["femwell"])
        with patch.dict(os.environ, {"ANSYS_LICENSE_FILE": "synthetic", "WORKER_TOKEN": "unused",
                                     "OPEN_SOURCE_WORKER_TOKEN": "unused", "LUMERICAL_MAPPING_FILE": "unused"}):
            self.assertFalse(set(femwell_environment()) & {"ANSYS_LICENSE_FILE", "WORKER_TOKEN",
                                                        "OPEN_SOURCE_WORKER_TOKEN", "LUMERICAL_MAPPING_FILE"})

    def test_effective_defaults_obey_tightened_pdk(self):
        s = strip()
        height = dict(s["parameters"][0], name="height", property="z span", bounds=[100, 300])
        s["parameters"] = [height]
        s["candidates"][0]["values"] = {"height": 220}
        self.assertEqual(preflight_guardrails(s)["status"], "ok")
        for minimum, height_nm in ((550, 220), (200, 220)):
            plan = deepcopy(s)
            plan["project_source"]["pdk"] = dict(CATALOG["limits"], min_width_nm=minimum,
                                                    min_feature_nm=230 if minimum == 200 else CATALOG["limits"]["min_feature_nm"])
            plan["candidates"][0]["values"]["height"] = height_nm
            with self.subTest(minimum=minimum):
                self.assertEqual(preflight_guardrails(plan)["diagnostic"]["code"], "GUARDRAIL_REJECTED")
                with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                    fem.solve(plan)
        tightened = deepcopy(s)
        tightened["project_source"]["pdk"] = dict(CATALOG["limits"], min_width_nm=550)
        tightened["parameters"] = [dict(s["parameters"][0], name="width", property="x span", bounds=[200, 1000])]
        tightened["candidates"][0]["values"] = {"width": 560}
        self.assertEqual(preflight_guardrails(tightened)["status"], "ok")
        tightened["candidates"][0]["values"]["width"] = 500
        self.assertEqual(preflight_guardrails(tightened)["diagnostic"]["code"], "GUARDRAIL_REJECTED")

    def test_te_fraction_target_direction(self):
        for comparator, target, valid in (("gte", .9, True), ("gte", 0, True), ("gte", 1, True),
                                          ("lte", 0, True), ("lte", 1, True),
                                          ("gte", -.1, True), ("lte", 1.1, True),
                                          ("gte", 1.1, False), ("lte", -.1, False)):
            spec = strip()
            spec["goals_v2"] = [dict(spec["goals_v2"][0], metric="te_fraction", comparator=comparator,
                                     threshold=target)]
            with self.subTest(comparator=comparator, target=target):
                report = preflight_guardrails(spec)
                self.assertEqual(report["status"] == "ok", valid)
                if not valid:
                    self.assertEqual(report["diagnostic"]["code"], "GUARDRAIL_REJECTED")

    def test_failure_label_and_next_poll(self):
        class Client:
            def __init__(self):
                self.calls = []

            def post(self, path, body):
                self.calls.append((path, body))
                return {"cancelled": False}

        with TemporaryDirectory() as root:
            client = Client()
            worker = Worker(client, "worker", "demo", Path(root))
            fem_spec = strip()
            fem_job = {"id": "fem-failed", "execution_mode": "demo", "spec": fem_spec,
                       "budget": {"max_trials": 1, "max_cost_units": 10, "timeout_seconds": 30},
                       "required_capabilities": {"backend_id": "l1_femwell"}}
            sax_job = deepcopy(fem_job)
            sax_job["id"] = "sax-failed"
            sax_job["required_capabilities"]["backend_id"] = "l1_sax_jax"
            sax_job["spec"]["solver_backend"] = "l1_sax_jax"
            def fake_start(command, **kwargs):
                result_file = Path(command[command.index("--result-file") + 1])
                if "failed" in str(result_file):
                    result_file.write_text(json.dumps({"error": "secret path /not-for-api"}))
                    return Mock(poll=Mock(return_value=23), returncode=23)
                result_file.write_text(json.dumps({"result": {
                    "schema_version": "2.0", "backend_id": "l1_femwell", "fidelity_tier": L1,
                    "solver_adapter": "mode_fde_femwell", "candidate_results": [], "summary": "next"
                }}))
                return Mock(poll=Mock(return_value=0), returncode=0)

            stderr = io.StringIO()
            with redirect_stderr(stderr), patch("photonpilot_worker.worker.start_job", side_effect=fake_start), \
                    patch("photonpilot_worker.worker.terminate_tree"):
                worker.run_job(sax_job, "lease", "lid", verified_manifest=[])
            self.assertEqual(client.calls[-1][1]["error"], "Open-source SAX job failed")

            source = OpenSourceWorker(client, "worker", Path(root) / "outbound", runtime_kind="linux")
            source.register = Mock(return_value={})
            pending = iter([fem_job, dict(fem_job, id="fem-next")])

            def claim():
                try:
                    return {"run": next(pending), "lease_token": "lease", "lease_id": "lid"}
                except StopIteration:
                    source.stop()
                    return {"run": None}

            source.claim_once = claim
            def handle(run, lease, lease_id):
                worker.run_job(run, lease, lease_id, verified_manifest=[])
            source.handle_job = handle

            with redirect_stderr(stderr), patch("photonpilot_worker.worker.start_job", side_effect=fake_start), \
                    patch("photonpilot_worker.worker.terminate_tree"), \
                    patch("photonpilot_worker.open_source_worker.time.sleep", return_value=None):
                source.serve(poll_interval=0)
            labels = [body["error"] for path, body in client.calls if path.endswith("/fail")]
            self.assertEqual(labels, ["Open-source SAX job failed", "Open-source Femwell job failed"])
            self.assertEqual(len([path for path, _ in client.calls if path.endswith("/complete")]), 1)
            self.assertNotIn("secret", " ".join(labels) + stderr.getvalue())
            self.assertNotIn("/not-for-api", stderr.getvalue())

    def test_capabilities(self):
        with patch.object(sys, "platform", "linux"), \
                patch("photonpilot_worker.open_source_worker.femwell_missing", return_value=[]):
            def caps(kind, platform):
                return probe_open_source_capabilities(runtime_kind=kind, platform_name=platform,
                                                      find_spec_fn=lambda name: name if name == "femwell" else None)
            for kind, platform in (("linux", "linux"), ("wsl2-linux", "linux-wsl2")):
                ready = caps(kind, platform)
                self.assertEqual(ready["backends"], ["l1_femwell"])
                self.assertEqual(ready["engines"], ["mode_fde"])
                self.assertEqual(ready["packs"], ["strip_waveguide"])
                self.assertEqual(ready["stacks"], ["soi_220nm"])
            self.assertFalse(caps("windows-native", "windows")["backends"])
            self.assertFalse(caps("linux", "darwin")["backends"])


@unittest.skipUnless(sys.platform == "linux" and find_spec("femwell"), "install the Linux femwell extra")
class VectorFDE(unittest.TestCase):
    def test_mesh_cells_match_nm_grid_at_boundaries(self):
        np, _, _, MeshTri, _ = fem.runtime()
        for width, mesh_nm, count in ((279.999, 20, 5096), (280, 20, 5096), (280.001, 20, 5194),
                                      (559.999, 20, 6468), (560, 20, 6468), (560.001, 20, 6566),
                                      (560, 10, 14560), (500, 20, 6174)):
            with self.subTest(width_nm=width, mesh_nm=mesh_nm):
                grid = MeshTri.init_tensor(fem._axis(np, width, mesh_nm, 2), fem._axis(np, 220, mesh_nm, 2))
                self.assertEqual(grid.nelements, count)
                self.assertEqual(fem.triangle_count(width, 220, mesh_nm, 2), count)
        for width, mesh_nm, count in ((280, 20, 5096), (560, 20, 6468),
                                      (560, 10, 14560), (500, 20, 6174)):
            spec = strip()
            spec["candidates"][0]["values"]["width"] = width
            spec["solver_settings"] = {"mesh_nm": mesh_nm, "boundary_um": 2}
            result = select(spec).run(spec)
            validate_result_v2(result, spec)
            row = result["candidate_results"][0]["metrics_map"]
            self.assertEqual(row["triangles"], count)
            self.assertLess(row["n_clad"], row["neff"])
            self.assertLess(row["neff"], row["n_core"])
            for false_count in (.25, count + 2):
                altered = deepcopy(result)
                altered["candidate_results"][0]["metrics_map"]["triangles"] = false_count
                with self.assertRaises(ValueError):
                    validate_result_v2(altered, spec)

    def test_mock_native_modal_count_is_not_proxy_count(self):
        from test_passive_engines import MockLumericalHost

        case = next(c for c in SUITE if c.name == "waveguide")
        for count in (8, 2, None):
            spec = case_spec(case, licensed=True)
            spec["solver_settings"] = {"boundary_condition": "Metal"}
            if count is not None:
                spec["solver_settings"]["num_modes"] = count
            with TemporaryDirectory() as root:
                folder = Path(root)
                result = attach_evidence_v2(spec, select(spec).run(
                    spec, api=SimpleNamespace(MODE=MockLumericalHost), work_dir=folder))
                reference = dict(mock_session=True, spec=spec, result=result, elapsed_s=.5,
                                 pairing_contract=build_pairing_contract(spec, result),
                                 numerical_settings=extract_numerical_settings(spec, result))
                archive = dict(format="photonbench-reference-v1", reference_source=OFFLINE,
                               provenance="analytic-demo", validation_status="demo_only",
                               cases={"waveguide": reference}, **calibration_metadata(OFFLINE))
                path = folder / "reference.json"
                path.write_text(json.dumps(archive), encoding="utf-8")
                with self.subTest(count=count):
                    report = paired_report(path, backends={"mode_fde": "l1_femwell"})
                    self.assertEqual(report["summary"]["overall"]["paired_cases"], 1)
                    pair = report["pairs"]["waveguide"]
                    self.assertEqual(pair["proxy"]["numerical_settings"]["num_modes"], 2)
                    self.assertEqual(pair["reference"]["numerical_settings"]["num_modes"], count or 8)
                    self.assertEqual(reference["spec"]["solver_settings"], spec["solver_settings"])
                pml_spec = deepcopy(spec)
                pml_spec["solver_settings"]["boundary_condition"] = "PML"
                pml_result = attach_evidence_v2(pml_spec, select(pml_spec).run(
                    pml_spec, api=SimpleNamespace(MODE=MockLumericalHost), work_dir=folder))
                archive["cases"]["waveguide"] = dict(mock_session=True, spec=pml_spec, result=pml_result,
                                                    elapsed_s=.5,
                                                    pairing_contract=build_pairing_contract(pml_spec, pml_result),
                                                    numerical_settings=extract_numerical_settings(pml_spec, pml_result))
                path.write_text(json.dumps(archive), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "boundary_condition|Femwell settings"):
                    paired_report(path, backends={"mode_fde": "l1_femwell"})

    def test_strip_convergence_and_evidence(self):
        s = strip()
        records = [offline_run(dict(s, solver_settings=dict(mesh_nm=h, boundary_um=d)))
                   for h, d in [(40, 2), (20, 2), (10, 2), (20, 3)]]
        coarse, middle, fine, expanded = [
            measurements(record, L1)[0]["baseline", "nominal"]["neff"] for record in records
        ]
        self.assertLess(abs(fine - middle), abs(middle - coarse))
        self.assertLess(abs(fine - middle), 0.004)
        self.assertLess(abs(expanded - middle), 1e-4)
        self.assertTrue(2.43 < fine < 2.46)
        rec = records[1]
        r = rec["result"]
        self.assertEqual((r["provenance"], r["validation_status"]), ("open-numerical", "needs_review"))
        self.assertEqual(rec["pairing_contract"]["boundary_condition"], "Metal")
        self.assertGreater(r["mode_table"][0]["overlap"], .95)
        self.assertLess(r["mode_table"][1]["overlap"], .1)
        self.assertIsNone(r["solver_telemetry"]["residual"])
        self.assertNotIn("IL_max_db", r["candidate_results"][0]["metrics_map"])
        for mutation in ("empty", "swapped", "neff", "width_nm", "te_fraction", "mesh_nm", "inflated-index", "fractional-triangles", "wrong-triangle-count", "fake-material"):
            bad = deepcopy(r)
            if mutation == "empty":
                bad["mode_table"].clear()
            elif mutation == "swapped":
                bad["mode_table"].reverse()
            elif mutation == "inflated-index":
                bad["mode_table"][0]["neff"] = 3.90
                bad["candidate_results"][0]["metrics_map"].update(neff=3.90, n_core=3.99)
            elif mutation == "fractional-triangles":
                bad["candidate_results"][0]["metrics_map"]["triangles"] = .25
            elif mutation == "wrong-triangle-count":
                bad["candidate_results"][0]["metrics_map"]["triangles"] += 2
            elif mutation == "fake-material":
                bad["candidate_results"][0]["metrics_map"]["n_core"] = 3.99
            else:
                bad["candidate_results"][0]["metrics_map"][mutation] += .01
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_result_v2(bad, rec["spec"])
        ref = dict(s, solver_backend="l0_analytic", fidelity_tier="L0_analytic", max_cost_units=1)
        with self.assertRaisesRegex(ValueError, "boundary_condition"):
            compare(rec, offline_run(ref), OFFLINE)
        compare(rec, offline_run(dict(ref, solver_settings={"boundary_condition": "Metal"})), OFFLINE)

    def test_normalized_geometry_and_mode_selection(self):
        s = strip()
        s["parameters"][0].update(unit="um", bounds=[.3, .7])
        s["candidates"][0]["values"]["width"] = .45
        s["wavelength_nm"].update(start=1500, stop=1540)
        r = select(s).run(s)
        m = r["candidate_results"][0]["metrics_map"]
        self.assertEqual((m["width_nm"], m["wavelength_nm"]), (450, 1520))
        self.assertTrue(2 < m["neff"] < 2.44)
        *mesh, _ = fem.runtime()
        def mode(n, te):
            return Mock(n_eff=n, te_fraction=te)
        with patch.object(fem, "runtime", return_value=(*mesh, Mock(return_value=[mode(1.7, .05), mode(2.4, .98)]))):
            self.assertEqual(select(s).run(s)["mode_table"][0]["neff"], 2.4)
        for first in (mode(2.4, .02), mode(1.7, .99), mode(complex(2.4, .1), .98), mode(float("nan"), .98)):
            with patch.object(fem, "runtime", return_value=(*mesh, Mock(return_value=[first, mode(1.7, .05)]))):
                with self.assertRaises(ValueError):
                    select(s).run(s)

"""P2b-3. Only the optional CPU suite imports SAX/JAX."""
from hashlib import sha256
from importlib.util import find_spec
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from benchmarks.photonbench_mini.l2_reference import offline_run, paired_report, open_source_paired_report
from benchmarks.photonbench_mini.m6_workstation import SUITE, case_spec, run_suite
from photonpilot_worker.engines.sax_jax_solver import solve_mzi
from photonpilot_worker.engines.sparam import write_sparam
from photonpilot_worker.guardrails import backend_key, contract_digest
from photonpilot_worker.open_source_worker import OpenSourceWorker
from photonpilot_worker.solvers import select
from photonpilot_worker.solvers.l1_fdms import DependencyMissing
from photonpilot_worker.worker import Worker, sax_missing

BACKEND = "l1_sax_jax"
REAL = all(find_spec(m) for m in ("sax", "jax"))


def circuit():
    spec = case_spec(next(c for c in SUITE if c.name == "circuit"))
    spec.update(execution_mode="demo", fidelity_tier="L1_fast_physics", solver_backend=BACKEND, max_cost_units=10)
    return spec


class Contract(unittest.TestCase):
    def test_reject_wrong_capability(self):
        spec = circuit()
        for change in (dict(device_pack="microring_resonator"), dict(engine="heat"),
                       dict(fidelity_tier="L0_analytic"), dict(execution_mode="lumerical"),
                       dict(project_source=dict(spec["project_source"], stack_id="sin_400nm")),
                       dict(project_source=dict(spec["project_source"], builder_id="wdm_ring_bank"))):
            with self.assertRaisesRegex(ValueError, "GUARDRAIL_REJECTED"):
                backend_key(dict(spec, **change))

    def test_no_fallback(self):
        with patch("photonpilot_worker.engines.sax_jax_solver.runtime", side_effect=DependencyMissing()):
            with self.assertRaises(DependencyMissing):
                select(circuit()).run(circuit())
        with patch("photonpilot_worker.worker._has_module", return_value=True), patch(
                "subprocess.run", return_value=Mock(returncode=1)):
            self.assertEqual(sax_missing(sys.executable), ["sax", "jax"])


@unittest.skipUnless(REAL, "install sax-jax extra")
class MZI(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sp = self.root / "splitter.sparam"
        self.spec = circuit()
        self.fixture()

    def fixture(self, omit=None):
        outputs = {"p1": [0.02, 0.], "p2": [0.68, 0.], "p3": [0.68, 0.]}
        outputs.pop(omit, None)
        write_sparam(self.sp, [dict(candidate_id="baseline", corner_id="nominal", port_in="p1",
                                    wavelength_nm=wl, outputs=outputs)
                               for wl in (1545., 1547.5, 1550., 1552.5, 1555.)], ports=["p1", "p2", "p3"])
        self.pin()

    def pin(self):
        self.digest = sha256(self.sp.read_bytes()).hexdigest()
        self.spec["upstream_artifacts"] = [dict(asset_id="splitter", role="sparam_compact_model", sha256=self.digest)]

    def solve(self):
        return offline_run(self.spec, upstream_files={"splitter": self.sp})

    def test_network_and_gradient(self):
        record = self.solve()
        self.assertEqual(record["pairing_contract"]["signal_ports"], ["p2"])
        result = record["result"]
        self.assertEqual(result["solver_adapter"], "interconnect_sax_jax")
        self.assertTrue(any("abs_error" in note for note in result["diagnosis"]))
        il = result["candidate_results"][0]["metrics_map"]["insertion_loss_db"]
        self.assertAlmostEqual(il, -10 * math.log10(2 * .68**2) + .032, places=6)
        _, grad, fd = solve_mzi([.68], [.68], [1.], [1.], .7)
        self.assertAlmostEqual(grad, -.68**2 * math.sin(.7), places=11)
        self.assertAlmostEqual(grad, fd, places=9)

    def test_unequal_arms_and_band(self):
        self.spec["parameters"].append(dict(name="delta_length_um", target_object="wg_arm_1",
                                            property="length", unit="um", bounds=[0., 500.]))
        self.spec["candidates"][0]["values"]["delta_length_um"] = 20.
        self.spec["goals_v2"][0].update(port_in="p1", port_out="p2", band_nm=[1547., 1551.])
        result = self.solve()["result"]
        power = [abs(complex(*row["outputs"]["p2"]))**2 for row in result["s_matrix"]
                 if 1547 <= row["wavelength_nm"] <= 1551]
        self.assertGreater(max(power) - min(power), 1e-4)
        self.assertAlmostEqual(result["candidate_results"][0]["metrics_map"]["insertion_loss_db"],
                               -10 * math.log10(min(power)), places=6)

    def test_sparse_evidence(self):
        for port in ("p2", "p3"):
            self.fixture(port)
            with self.assertRaises(ValueError):
                self.solve()
        self.fixture("p1")
        metrics = self.solve()["result"]["candidate_results"][0]["metrics_map"]
        self.assertNotIn("return_loss_min_db", metrics)
        self.assertNotIn("crosstalk_max_db", metrics)
        self.spec["goals_v2"][0]["metric"] = "return_loss_min_db"
        with self.assertRaises(ValueError):
            self.solve()
        self.sp.write_bytes(b"# ports: p1,p2,p3\n" + self.sp.read_bytes())
        self.pin()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.solve()

    def test_invalid_modes_grid_and_passivity(self):
        self.spec["port_mappings"] = [{"port_id": "p1", "mode_index": 2}]
        with self.assertRaisesRegex(ValueError, "mode_index"):
            select(self.spec).run(self.spec, upstream_files={"splitter": self.sp})
        self.spec.pop("port_mappings")
        original = self.sp.read_text()
        for invalid, reason in ((original.replace("6.800000000000e-01", "9.000000000000e-01"), "passivity"),
                                (original.replace('"TE0"', '"TM0"'), "polarization"),
                                (original.replace("e+14 ", "e+13 "), "extrapolation")):
            self.sp.write_text(invalid)
            self.pin()
            with self.assertRaisesRegex(ValueError, reason):
                select(self.spec).run(self.spec, upstream_files={"splitter": self.sp})

    def test_reports(self):
        run_suite(self.root / "offline")
        for report in (paired_report, open_source_paired_report):
            data = report(self.root / "offline/reference.json", backends={"interconnect": BACKEND})
            self.assertEqual(data["summary"]["overall"]["paired_cases"], 11)
            self.assertEqual(data["pairs"]["circuit"]["proxy"]["backend_id"], BACKEND)

    def test_open_worker(self):
        client = Mock()
        client.upstream_artifact.return_value = (self.digest, self.sp)
        client.post.return_value = {"cancelled": False}
        client.upload_artifact.return_value = {"asset_id": "output"}
        worker = OpenSourceWorker(client, "cpu", self.root)
        self.assertEqual(worker.capabilities()["backends"], [BACKEND])
        self.assertIn(BACKEND, Worker(client, "cpu", "demo", self.root).capabilities()["backends"])
        frozen = dict(execution_mode="demo", engine="interconnect", backend_id=BACKEND,
                      fidelity_tier="L1_fast_physics", stack_id="soi_220nm",
                      device_pack="interconnect_circuit", contract_digest=contract_digest())
        worker.handle_job(dict(id="run", execution_mode="demo", required_capabilities=frozen,
                               spec=self.spec, budget=dict(max_trials=1, max_cost_units=10, timeout_seconds=90)),
                          "lease", "id")
        endpoint, payload = client.post.call_args.args
        self.assertTrue(endpoint.endswith("/complete"), endpoint)
        result = json.loads(payload)["result"]
        self.assertEqual((result["backend_id"], result["solver_adapter"], result["provenance"],
                          result["validation_status"]),
                         (BACKEND, "interconnect_sax_jax", "open-numerical", "needs_review"))

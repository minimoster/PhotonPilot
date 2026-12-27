import unittest
from unittest.mock import Mock

from test_passive_engines import make_pack_spec
from photonpilot_worker.engines.fdtd_solver import _extract_native_fdtd
from photonpilot_worker.engines.passive_common import compute_trial_metrics_and_verdicts as calculate


class MmiEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.spec = make_pack_spec("mmi_splitter", engine="fdtd", builder_id="mmi_2x2",
                                   execution_mode="lumerical", wl_points=3)
        self.spec["wavelength_nm"].update(start=1550, stop=1550, points=1)
        self.spec["goals_v2"] = [
            dict(id=key, metric=key, threshold=0.2, comparator="lte")
            for key in ("imbalance_max_db", "modal_imbalance_max_db")
        ]
        self.app = Mock()
        self.app.getnamed.side_effect = lambda obj, prop: self.source if prop == "source port" else 1
        self.source = "p1"
        self.app.getresult.side_effect = self.dataset

    def dataset(self, obj, key):
        if key == "S":
            return dict(wavelength_nm=[1550], n=[[1], [2]], S=[[0.5 if obj.endswith("3") else 0.4, 0.01]])
        if key == "T":
            return dict(wavelength_nm=[1550], T=[0.5])
        return {}

    def extract(self):
        return _extract_native_fdtd(self.app, self.spec, "FDTD", [1550])

    def test_separate_verdicts(self):
        trial = self.extract()
        metrics, verdicts, _ = calculate(self.spec, trial)
        self.assertEqual(metrics["native_T_EL_max_db"], 0)
        self.assertEqual(verdicts, {"imbalance_max_db": True, "modal_imbalance_max_db": False})
        del trial["native_t"]
        with self.assertRaises(ValueError):
            calculate(self.spec, trial)

    def test_unverified_source_and_mode_axis(self):
        self.app.getnamed.side_effect = lambda obj, prop: "p1" if prop == "source port" else "mode 2"
        with self.assertRaisesRegex(ValueError, "source"):
            self.extract()
        self.app.getnamed.side_effect = lambda obj, prop: "p1" if prop == "source port" else "mode 1"
        for labels in ([], [1, 1], [2, 3]):
            self.app.getresult.side_effect = lambda obj, key: (
                dict(self.dataset(obj, key), n=labels) if key == "S" else self.dataset(obj, key)
            )
            with self.assertRaisesRegex(ValueError, "mode"):
                self.extract()

    def test_modal_only_requires_no_native_verdict(self):
        self.app.getresult.side_effect = lambda obj, key: {} if key == "T" else self.dataset(obj, key)
        trial = self.extract()
        self.spec["goals_v2"] = self.spec["goals_v2"][1:]
        metrics, _, _ = calculate(self.spec, trial)
        self.assertNotIn("imbalance_max_db", metrics)
        self.assertNotIn("native_T_EL_max_db", metrics)

    def test_revalidate_column_and_modes(self):
        from photonpilot_worker.engines.passive_common import build_v2_result
        from photonpilot_worker.physics_gates_v2 import evaluate_v2

        result = build_v2_result(self.spec, solver_adapter="lumerical",
                                 trial_outputs=[("c0", "nominal", self.extract())],
                                 assumptions=["offline"], emit_sparam=False)
        evaluate_v2(self.spec, result)
        sample = result["s_matrix"][0]
        for key, invalid in (("port_in", "p2"), ("mode_indices", {}), ("native_t", {"p3": 0.5})):
            original = sample[key]
            sample[key] = invalid
            with self.assertRaises(ValueError):
                evaluate_v2(self.spec, result)
            sample[key] = original

    def test_source_and_mode(self):
        self.source = "p2"
        with self.assertRaises(ValueError):
            self.extract()
        for goal in self.spec["goals_v2"]:
            goal["port_in"] = "p2"
        self.spec["port_mappings"] = [
            dict(port_id=p, monitor_object=p, result_dataset="S", mode_index=2 if p == "p3" else 1)
            for p in ("p1", "p2", "p3", "p4")
        ]
        trial = self.extract()
        self.assertEqual(trial["port_in"], "p2")
        self.assertEqual(trial["s_by_wl"][0][1]["p3"], [0.01, 0])
        self.spec["port_mappings"][2]["mode_index"] = 3
        with self.assertRaises(ValueError):
            self.extract()

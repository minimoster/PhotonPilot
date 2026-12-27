import unittest
from unittest.mock import Mock

from photonpilot_worker.engines.fdtd_solver import _extract_native_fdtd
from photonpilot_worker.engines.passive_common import build_v2_result
from photonpilot_worker.physics_gates_v2 import evaluate_v2
from test_passive_engines import make_pack_spec


class SpectrumTests(unittest.TestCase):
    def setUp(self):
        self.spec = make_pack_spec("mmi_splitter", engine="fdtd", builder_id="mmi_1x2")
        self.grid = [1520, 1535, 1550, 1565, 1580]
        self.data = {
            "p1": {"S": [0] * 5, "wavelength_nm": self.grid},
            "p2": {"S": [.67, .67, .4, .67, .67], "lambda": [[w * 1e-9] for w in self.grid]},
            "p3": {"S": [.63, .63, .8, .63, .63], "wavelength_um": [w / 1000 for w in self.grid]},
        }

    def extract(self):
        app = Mock()
        app.getresult.side_effect = lambda obj, key: self.data[obj.split("::")[-1]] if key == "S" else {}
        return _extract_native_fdtd(app, self.spec, "FDTD", self.grid)

    def test_source_grid(self):
        for change in ({"S": [.63] * 4}, {"wavelength_um": [1.52, 1.535, 1.565, 1.58]},
                       {"wavelength_um": self.grid}, {"wavelength_um": [1.55] * 5}, {}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.data["p3"] = {"S": [.63] * 5, **change}
                self.extract()

    def test_mapped_power_requires_matching_axis(self):
        self.spec["port_mappings"] = [
            dict(port_id=p, monitor_object=p, result_dataset="S") for p in self.data
        ]
        self.data["p2"] = {"T_forward": [.4] * 5, "wavelength": [w / 1000 for w in self.grid],
                           "wavelength_unit": "um"}
        self.assertAlmostEqual(self.extract()["s_by_wl"][2][1]["p2"][0], .4 ** .5)
        self.data["p2"]["wavelength_unit"] = "nm"
        with self.assertRaises(ValueError):
            self.extract()

    def test_result_grid_and_metrics(self):
        result = build_v2_result(self.spec, solver_adapter="analytic-demo",
                                 trial_outputs=[("c0", "nominal", self.extract())],
                                 assumptions=["demo_only"], emit_sparam=False)
        evaluate_v2(self.spec, result)
        self.assertEqual(result["candidate_results"][0]["metrics_map"]["IL_max_db"], 7.9588)
        rows = result["s_matrix"]
        center = rows.pop(2)
        with self.assertRaises(ValueError):
            evaluate_v2(self.spec, result)
        rows.insert(2, center)
        out = center["outputs"]
        out["p2"], out["p3"] = out["p3"], out["p2"]
        with self.assertRaises(ValueError):
            evaluate_v2(self.spec, result)

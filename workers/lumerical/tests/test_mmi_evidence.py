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
        for labels in ([], [1], [1, 1], [2, 3]):
            self.app.getresult.side_effect = lambda obj, key: (
                dict(self.dataset(obj, key), n=labels) if key == "S" else self.dataset(obj, key)
            )
            with self.assertRaisesRegex(ValueError, "mode"):
                self.extract()
        # Multi-label nested [real, imag] pair must also be rejected as an ambiguous mode axis.
        self.app.getresult.side_effect = lambda obj, key: (
            dict(wavelength_nm=[1550], n=[1, 2], S=[[[0.5, 0.01], [0.4, 0.02]]])
            if key == "S" else self.dataset(obj, key)
        )
        with self.assertRaisesRegex(ValueError, "ambiguous mode axis"):
            self.extract()
        # Single-label scalar complex sample is accepted without ambiguity.
        self.app.getresult.side_effect = lambda obj, key: (
            dict(wavelength_nm=[1550], n=[1], S=[0.5 + 0.01j if obj.endswith("3") else 0.4 + 0.01j])
            if key == "S" else self.dataset(obj, key)
        )
        single = self.extract()
        self.assertEqual(single["s_by_wl"][0][1]["p3"], [0.5, 0.01])

    def test_modal_only_requires_no_native_verdict(self):
        self.app.getresult.side_effect = lambda obj, key: {} if key == "T" else self.dataset(obj, key)
        trial = self.extract()
        self.spec["goals_v2"] = self.spec["goals_v2"][1:]
        metrics, _, _ = calculate(self.spec, trial)
        self.assertNotIn("imbalance_max_db", metrics)
        self.assertNotIn("native_T_EL_max_db", metrics)

    def test_modal_band_does_not_require_optional_native_t(self):
        from photonpilot_worker.engines.passive_common import build_v2_result
        from photonpilot_worker.physics_gates_v2 import evaluate_v2

        trial = self.extract()
        self.spec["wavelength_nm"].update(start=1500, stop=1600, points=3)
        _, outputs = trial["s_by_wl"][0]
        trial["s_by_wl"] = [(wl, outputs) for wl in (1500, 1550, 1600)]
        powers = [{"p3": x, "p4": 0.5} for x in (0.25, 0.5, 0.5)]
        trial.pop("native_t")

        def run(goals, data):
            self.spec["goals_v2"] = goals
            result = build_v2_result(self.spec, solver_adapter="lumerical",
                                     trial_outputs=[("c0", "nominal", data)],
                                     assumptions=["offline"], emit_sparam=False)
            evaluate_v2(self.spec, result)
            return result["candidate_results"][0]

        with_t = dict(trial, native_t=powers)
        for edge in (1549.9999999995, 1550.0000000005):
            for metric in ("modal_IL_max_db", "IL_max_db", "il_db", "il_max_db", "modal_imbalance_max_db"):
                modal = dict(id="modal", metric=metric, comparator="lte", threshold=2, band_nm=[edge, edge])
                expected = run([modal], trial)
                actual = run([modal], with_t)
                self.assertEqual(actual["metrics_map"][metric], expected["metrics_map"][metric])
                self.assertEqual(actual["goal_verdicts"], expected["goal_verdicts"])
                self.assertEqual(actual["numeric_passes"], metric == "modal_imbalance_max_db")
                self.assertEqual(actual["metrics_map"]["native_T_IM_max_db"], 3.0103)

        modal = dict(id="modal", metric="modal_IL_max_db", comparator="lte", threshold=7,
                     band_nm=[1549.9999999995] * 2)
        full = dict(id="full", metric="native_T_IM_max_db", comparator="lte", threshold=1)
        sub = dict(full, id="sub", band_nm=[1550, 1600])
        for goals in ([modal, full, sub], [sub, full, modal]):
            self.assertEqual(run(goals, with_t)["goal_verdicts"], {"modal": True, "full": False, "sub": True})
        for metric in ("native_T_IM_max_db", "native_T_EL_max_db", "imbalance_max_db"):
            with self.assertRaisesRegex(ValueError, "No native T in band"):
                run([modal, dict(sub, metric=metric, band_nm=modal["band_nm"])], with_t)
            with self.assertRaisesRegex(ValueError, "not produced"):
                run([modal, dict(sub, metric=metric)], trial)
        with self.assertRaises(ValueError):
            run([dict(modal, band_nm=[1551, 1551])], with_t)
        powers[0]["p3"] = -1
        with self.assertRaisesRegex(ValueError, "Invalid native T"):
            run([modal], with_t)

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

        row = result["candidate_results"][0]
        row["metrics_map"]["modal_imbalance_max_db"] = 0
        row["goal_verdicts"]["modal_imbalance_max_db"] = True
        row["numeric_passes"] = True
        with self.assertRaisesRegex(ValueError, "inconsistent with S"):
            evaluate_v2(self.spec, result)

    def test_p2_scoped_modal_il(self):
        self.spec["goals_v2"] = [dict(id="il", metric="modal_IL_max_db", comparator="lte",
                                      threshold=8, port_in="p2", port_out="p4", band_nm=[1550, 1551])]
        modes = {"p4": 2, "p2": 1, "p3": 1, "p1": 1}
        self.spec["port_mappings"] = [
            dict(port_id=p, monitor_object=p, result_dataset="S", mode_index=m) for p, m in modes.items()
        ]
        trial = dict(port_in="p2", mode_indices=modes, s_by_wl=[
            (1550, {"p1": [0, 0], "p2": [0, 0], "p3": [0.5, 0], "p4": [0.4, 0]}),
            (1560, {"p1": [0, 0], "p2": [0, 0], "p3": [0, 0.5], "p4": [0, 0.25]}),
        ])
        metrics, verdicts, passes = calculate(self.spec, trial)
        self.assertEqual(metrics["modal_IL_max_db"], 7.9588)
        self.assertEqual(metrics["IL_max_db"], 6.0206)
        self.assertEqual(metrics["modal_imbalance_max_db"], 6.0206)
        self.assertTrue(verdicts["il"] and passes)
        self.spec["goals_v2"][0]["band_nm"] = [1551, 1552]
        with self.assertRaisesRegex(ValueError, "band"):
            calculate(self.spec, trial)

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

    def test_multi_goal_per_goal_scoping_and_aliases(self):
        from copy import deepcopy
        from photonpilot_worker.engines.passive_common import build_v2_result
        from photonpilot_worker.physics_gates_v2 import evaluate_v2

        trial = dict(
            ports=["p1", "p2", "p3", "p4"],
            port_in="p1",
            mode_indices={"p1": 1, "p2": 1, "p3": 1, "p4": 1},
            native_t=[{"p3": 0.51114088, "p4": 0.48878179}],
            s_by_wl=[(1550.0, {
                "p1": [0.000291216129, 0.00276609453],
                "p2": [0.00115070493, 0.00003121219],
                "p3": [-0.03470233, -0.43564657],
                "p4": [0.41847313, -0.04289803],
            })],
        )
        p4_goal = dict(id="il_p4", metric="modal_IL_max_db", comparator="lte", threshold=7.35, port_out="p4")
        p3_goal = dict(id="il_p3", metric="modal_IL_max_db", comparator="lte", threshold=7.35, port_out="p3")
        default_goal = dict(id="il_default", metric="modal_IL_max_db", comparator="lte", threshold=7.35)

        # Both goal orders and default port vs explicit p4 must agree and reject forged all-pass.
        for goals, pass_id in (
            ([p4_goal, p3_goal], "il_p3"),
            ([p3_goal, p4_goal], "il_p3"),
            ([p4_goal, default_goal], "il_default"),
        ):
            self.spec["goals_v2"] = goals
            result = build_v2_result(self.spec, solver_adapter="lumerical",
                                     trial_outputs=[("c0", "nominal", trial)],
                                     assumptions=["offline"], emit_sparam=False)
            row = result["candidate_results"][0]
            self.assertEqual(row["metrics_map"]["modal_IL_max_db"], 7.189844)
            self.assertEqual(row["goal_verdicts"], {"il_p4": False, pass_id: True})
            self.assertFalse(row["numeric_passes"])
            evaluate_v2(self.spec, result)

            forged = deepcopy(result)
            forged["candidate_results"][0]["goal_verdicts"]["il_p4"] = True
            forged["candidate_results"][0]["numeric_passes"] = True
            with self.assertRaises(ValueError):
                evaluate_v2(self.spec, forged)

        # Unscoped il_db alias must use default p3, never inherit a preceding p4 IL_max_db goal.
        for goals in (
            [dict(id="il_p4", metric="IL_max_db", comparator="lte", threshold=7.35, port_out="p4"),
             dict(id="alias", metric="il_db", comparator="lte", threshold=7.35)],
            [dict(id="alias", metric="il_db", comparator="lte", threshold=7.35),
             dict(id="il_p4", metric="IL_max_db", comparator="lte", threshold=7.35, port_out="p4")],
        ):
            self.spec["goals_v2"] = goals
            result = build_v2_result(self.spec, solver_adapter="lumerical",
                                     trial_outputs=[("c0", "nominal", trial)],
                                     assumptions=["offline"], emit_sparam=False)
            row = result["candidate_results"][0]
            self.assertEqual(row["metrics_map"]["IL_max_db"], 7.521249)
            self.assertEqual(row["metrics_map"]["il_db"], 7.189844)
            self.assertEqual(row["goal_verdicts"], {"il_p4": False, "alias": True})
            self.assertFalse(row["numeric_passes"])
            evaluate_v2(self.spec, result)

            tampered = deepcopy(result)
            tampered["candidate_results"][0]["metrics_map"]["il_db"] = 7.521249
            tampered["candidate_results"][0]["goal_verdicts"]["alias"] = False
            with self.assertRaises(ValueError):
                evaluate_v2(self.spec, tampered)

        # Distinct sub-bands on the same metric evaluate independently in either order.
        band_spec = deepcopy(self.spec)
        band_spec["wavelength_nm"].update(start=1550, stop=1560, points=2)
        band_trial = dict(
            ports=["p1", "p2", "p3", "p4"],
            port_in="p1",
            mode_indices={"p1": 1, "p2": 1, "p3": 1, "p4": 1},
            s_by_wl=[
                (1550.0, {"p1": [0, 0], "p2": [0, 0], "p3": [0.5, 0], "p4": [0.4, 0]}),
                (1560.0, {"p1": [0, 0], "p2": [0, 0], "p3": [0.4, 0], "p4": [0.5, 0]}),
            ],
        )
        b1 = dict(id="b1", metric="modal_IL_max_db", comparator="lte", threshold=7.0, band_nm=[1550, 1551])
        b2 = dict(id="b2", metric="modal_IL_max_db", comparator="lte", threshold=7.0, band_nm=[1559, 1560])
        for goals in ([b1, b2], [b2, b1]):
            band_spec["goals_v2"] = goals
            result = build_v2_result(band_spec, solver_adapter="lumerical",
                                     trial_outputs=[("c0", "nominal", band_trial)],
                                     assumptions=["offline"], emit_sparam=False)
            row = result["candidate_results"][0]
            self.assertEqual(row["metrics_map"]["modal_IL_max_db"], 7.9588)
            self.assertEqual(row["goal_verdicts"], {"b1": True, "b2": False})
            self.assertFalse(row["numeric_passes"])
            evaluate_v2(band_spec, result)
            forged = deepcopy(result)
            forged["candidate_results"][0]["goal_verdicts"]["b2"] = True
            forged["candidate_results"][0]["numeric_passes"] = True
            with self.assertRaises(ValueError):
                evaluate_v2(band_spec, forged)

        # Unexpressible conflicting scopes on non-recomputed metrics must be rejected explicitly.
        band_spec["goals_v2"] = [
            dict(id="er1", metric="ER_min_db", comparator="gte", threshold=10, band_nm=[1550, 1551]),
            dict(id="er2", metric="ER_min_db", comparator="gte", threshold=10, band_nm=[1559, 1560]),
        ]
        with self.assertRaisesRegex(ValueError, "Conflicting goal scopes"):
            calculate(band_spec, band_trial)

    def test_threshold_rounding_boundary(self):
        from copy import deepcopy
        from photonpilot_worker.engines.passive_common import build_v2_result
        from photonpilot_worker.physics_gates_v2 import evaluate_v2

        trial = dict(
            ports=["p1", "p2", "p3", "p4"],
            port_in="p1",
            mode_indices={"p1": 1, "p2": 1, "p3": 1, "p4": 1},
            native_t=[{"p3": 0.51114088, "p4": 0.48878179}],
            s_by_wl=[(1550.0, {
                "p1": [0.000291216129, 0.00276609453],
                "p2": [0.00115070493, 0.00003121219],
                "p3": [-0.03470233, -0.43564657],
                "p4": [0.41847313, -0.04289803],
            })],
        )
        for thr, want_pass, forged_val in (
            (7.18984395, False, 7.1898439),
            (7.189844, True, 7.1898441),
            (7.18984405, True, 7.1898441),
        ):
            self.spec["goals_v2"] = [dict(id="il", metric="modal_IL_max_db", comparator="lte", threshold=thr)]
            result = build_v2_result(self.spec, solver_adapter="lumerical",
                                     trial_outputs=[("c0", "nominal", trial)],
                                     assumptions=["offline"], emit_sparam=False)
            row = result["candidate_results"][0]
            self.assertEqual(row["metrics_map"]["modal_IL_max_db"], 7.189844)
            self.assertEqual(row["goal_verdicts"]["il"], want_pass)
            self.assertEqual(row["numeric_passes"], want_pass)
            evaluate_v2(self.spec, result)

            forged = deepcopy(result)
            forged["candidate_results"][0]["metrics_map"]["modal_IL_max_db"] = forged_val
            forged["candidate_results"][0]["goal_verdicts"]["il"] = not want_pass
            forged["candidate_results"][0]["numeric_passes"] = not want_pass
            with self.assertRaises(ValueError):
                evaluate_v2(self.spec, forged)

    def test_high_precision_halfway_tie_determinism(self):
        from copy import deepcopy
        from decimal import Decimal, ROUND_HALF_EVEN, localcontext
        from photonpilot_worker.engines.passive_common import build_v2_result
        from photonpilot_worker.physics_gates_v2 import evaluate_v2

        # Exact counterexample P3=P4=0.43702645259632383+0i: exact IL=7.18984550000000047... -> 7.189846.
        amp = 0.43702645259632383
        trial = dict(
            ports=["p1", "p2", "p3", "p4"],
            port_in="p1",
            mode_indices={"p1": 1, "p2": 1, "p3": 1, "p4": 1},
            native_t=[{"p3": 0.5, "p4": 0.5}],
            s_by_wl=[(1550.0, {"p1": [0.0, 0.0], "p2": [0.0, 0.0], "p3": [amp, 0.0], "p4": [amp, 0.0]})],
        )
        self.spec["goals_v2"] = [dict(id="il", metric="modal_IL_max_db", comparator="lte", threshold=7.189845)]
        res = build_v2_result(self.spec, solver_adapter="lumerical",
                              trial_outputs=[("c0", "nominal", trial)],
                              assumptions=["offline"], emit_sparam=False)
        row = res["candidate_results"][0]
        self.assertEqual(row["metrics_map"]["modal_IL_max_db"], 7.189846)
        self.assertEqual(row["metrics_map"]["IL_max_db"], 7.189846)
        self.assertFalse(row["goal_verdicts"]["il"])
        self.assertFalse(row["numeric_passes"])
        evaluate_v2(self.spec, res)

        forged = deepcopy(res)
        forged["candidate_results"][0]["metrics_map"]["modal_IL_max_db"] = 7.189845
        forged["candidate_results"][0]["metrics_map"]["IL_max_db"] = 7.189845
        forged["candidate_results"][0]["goal_verdicts"]["il"] = True
        forged["candidate_results"][0]["numeric_passes"] = True
        with self.assertRaises(ValueError):
            evaluate_v2(self.spec, forged)

        # Sweep 24 modal IL and 24 native T EL even/odd half-tie candidates and neighbors against 80-digit Decimal.
        with localcontext() as ctx:
            ctx.prec = 80
            for i in range(24):
                v = 7.1898445 + i / 1e6
                for delta in (-1e-9, 0.0, 1e-9):
                    a = 10.0 ** (-(v + delta) / 20.0)
                    da = Decimal.from_float(a)
                    want_il = float((Decimal(-10) * (da * da).log10()).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN))
                    trial["s_by_wl"][0][1]["p3"] = trial["s_by_wl"][0][1]["p4"] = [a, 0.0]
                    thr = round(v - 0.0000005, 6)
                    self.spec["goals_v2"] = [dict(id="il", metric="modal_IL_max_db", comparator="lte", threshold=thr)]
                    r_il = build_v2_result(self.spec, solver_adapter="lumerical",
                                           trial_outputs=[("c0", "nominal", trial)],
                                           assumptions=["offline"], emit_sparam=False)
                    self.assertEqual(r_il["candidate_results"][0]["metrics_map"]["modal_IL_max_db"], want_il)
                    self.assertEqual(r_il["candidate_results"][0]["goal_verdicts"]["il"], want_il <= thr)
                    evaluate_v2(self.spec, r_il)

                vt = 0.1898445 + i / 1e6
                t_val = 10.0 ** (-vt / 10.0) / 2.0
                dt = Decimal.from_float(t_val)
                want_el = float((Decimal(-10) * (dt + dt).log10()).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN))
                trial["s_by_wl"][0][1]["p3"] = trial["s_by_wl"][0][1]["p4"] = [0.4, 0.0]
                trial["native_t"] = [{"p3": t_val, "p4": t_val}]
                thr_t = round(0.189844 + i / 1e6, 6)
                self.spec["goals_v2"] = [dict(id="el", metric="native_T_EL_max_db", comparator="lte", threshold=thr_t)]
                r_el = build_v2_result(self.spec, solver_adapter="lumerical",
                                       trial_outputs=[("c0", "nominal", trial)],
                                       assumptions=["offline"], emit_sparam=False)
                self.assertEqual(r_el["candidate_results"][0]["metrics_map"]["native_T_EL_max_db"], want_el)
                self.assertEqual(r_el["candidate_results"][0]["goal_verdicts"]["el"], want_el <= thr_t)
                evaluate_v2(self.spec, r_el)


class TrialReuseTest(unittest.TestCase):
    def test_full_band_reuses_verified_column_only_within_trial(self):
        from unittest.mock import patch
        from photonpilot_worker.engines import passive_common

        spec = dict(engine="fdtd", execution_mode="lumerical", device_pack="mmi_splitter",
                    project_source={"builder_id": "mmi_2x2"}, goals_v2=[
                        dict(id="il", metric="il_db", port_out="p3", threshold=4,
                             comparator="lte", band_nm=[1500, 1600]),
                        dict(id="im", metric="imbalance_max_db", threshold=0.2,
                             comparator="lte", band_nm=[1500, 1600]),
                    ])
        ports = ["p1", "p2", "p3", "p4"]
        rows = [(1500 + 100*x, dict(zip(ports, ([v, 0.01] for v in
                 (0.03, 0.02, 0.67 + 0.01*x, 0.68 - 0.01*x))))) for x in (0, 0.5, 1)]
        data = dict(ports=ports, s_by_wl=rows, port_in="p1", mode_indices=dict.fromkeys(ports, 1),
                    native_t=[{p: out[p][0]**2 + 0.01**2 for p in ports[2:]} for _, out in rows])
        with patch.object(passive_common, "_port_power_dec", wraps=passive_common._port_power_dec) as power:
            metrics, verdicts, passed = calculate(spec, data)
            self.assertEqual((verdicts, passed), ({"il": True, "im": True}, True))
            self.assertEqual(metrics["il_db"], 3.477537)
            self.assertEqual(metrics["imbalance_max_db"], 0.128654)
            self.assertLessEqual(power.call_count, 2 * len(rows))
        # Same samples, different band midpoint. A stale full-band result would pass.
        spec["goals_v2"] = [dict(id="center", metric="center_wavelength_error_nm",
                                 threshold=52, comparator="lte", band_nm=[1490, 1600])]
        self.assertEqual(calculate(spec, data)[1], {"center": False})
        data["native_t"][1]["p4"] = -1
        with self.assertRaisesRegex(ValueError, "Invalid native T"):
            calculate(spec, data)

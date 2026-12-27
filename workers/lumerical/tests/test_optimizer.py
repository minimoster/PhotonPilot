import math
import random
import sys
import unittest
from photonpilot_worker.optimizer import suggest,suggest_vectors

class OptimizerTest(unittest.TestCase):
    def test_extreme_scores(self):
        limit = sys.float_info.max
        for scores in [(1e200, -1e200), (1e308, -1e308), (1e308, 1e308),
                       (limit, -limit), (-limit, -limit)]:
            with self.subTest(scores=scores):
                rows = [dict(width_um=x, score=y) for x, y in enumerate(scores, 1)]
                result = suggest(rows, 4)
                self.assertEqual(result["strategy"], "gp_ei")
                self.assertTrue(result["candidates"])
                for c in result["candidates"]:
                    self.assertTrue(.8 <= c["widths_um"][0] <= 3.)
                    self.assertTrue(math.isfinite(c["predicted_mean"]))
                    self.assertTrue(0 <= c["uncertainty"] <= limit)

    def test_invalid_observation(self):
        for row in [{}, {"score": 1}, *[dict(width_um=1, score=0) | {key: v}
                    for key in ("width_um", "score") for v in (math.nan, math.inf, -math.inf)]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                suggest([row], 1)

    def test_vector_single_step_precision(self):
        for hi, initial, seed in [(2e-6, [0., 2e-6], 0), (4e-7, [0.], 42)]:
            with self.subTest(hi=hi):
                history = [dict(x=[x], score=1/(i+1), physics_ok=True) for i, x in enumerate(initial)]
                for _ in range(5):
                    x = suggest_vectors(history, 1, [(0., hi)], seed=seed)[0]["x"]
                    self.assertNotIn(x, [row["x"] for row in history])
                    history.append(dict(x=x, score=.25, physics_ok=True))
        cold = [suggest_vectors([], 1, [(0., 4e-7)], seed=s)[0]["x"][0] for s in range(20)]
        self.assertEqual(len(set(cold)), 20)

    def test_vector_local_precision(self):
        for hi, budget in [(1e-6, 1), (1e-6, 2), (2e-6, 1)]:
            with self.subTest(hi=hi, budget=budget):
                c = hi / 2
                history = [dict(x=[c], score=1., physics_ok=True)]
                rows = suggest_vectors(history, budget, [(0., hi)], seed=42,
                                       local_center=[c], local_radius=.08)
                self.assertEqual(len(rows), budget)
                for row in rows:
                    v = row["x"][0]
                    self.assertTrue(c - .08*hi <= v <= c + .08*hi, v)
                    self.assertNotEqual(v, c)

    def test_narrow_vectors_stay_in_bounds_and_distinct(self):
        for lo, hi in [(1e-7, 2e-7), (.1234561, .1234569), (0., 2e-6)]:
            for history in ([], [dict(x=[lo], score=1., physics_ok=True)]):
                rows = suggest_vectors(history, 8, [(lo, hi)])
                values = [row["x"][0] for row in rows]
                with self.subTest(bounds=(lo, hi), warm=bool(history)):
                    self.assertTrue(all(lo <= v <= hi for v in values), values)
                with self.subTest(distinct=(lo, hi), warm=bool(history)):
                    self.assertEqual(len(set(values)), 8, values)

    def test_three_rounds_outperform_seeded_random_on_fixture(self):
        objective=lambda x: 12.-70*(x-2.31)**2
        h=[dict(width_um=x,score=objective(x),physics_status="screened") for x in [1.3,1.95]]
        h.append(dict(width_um=2.8,score=999.,physics_status="physically_invalid"))
        seed=42; rng=random.Random(seed)
        random_best=max([h[0]["score"],h[1]["score"]]+[objective(rng.uniform(.8,3)) for _ in range(3)])
        # Legacy suggest at 2fdffe4f, seed 42: width (um), mean, uncertainty.
        trajectory = [
            (2.153516, 5.69865994, 13.56039827),
            (2.398438, 5.29851108, 10.68434928),
            (2.596094, 9.62505880, 6.17081485),
        ]
        for width, mean, uncertainty in trajectory:
            out=suggest(h,1,seed=seed)
            self.assertEqual(out,suggest(h,1,seed=seed))
            self.assertEqual(out["invalid_excluded"],1)
            proposed=out["candidates"][0]
            x=proposed["widths_um"][0]
            self.assertAlmostEqual(x, width, delta=5e-7)
            self.assertAlmostEqual(proposed["predicted_mean"], mean, delta=1e-6)
            self.assertAlmostEqual(proposed["uncertainty"], uncertainty, delta=1e-6)
            self.assertNotEqual(x,2.8)
            self.assertGreater(proposed["uncertainty"],0)
            h.append(dict(width_um=x,score=objective(x),physics_status="screened"))
        self.assertGreater(max(r["score"] for r in h if r["physics_status"]=="screened"),random_best)
    def test_stratification_and_policy(self):
        out=suggest([],4)
        self.assertEqual(out["strategy"],"latin_hypercube")
        self.assertEqual(len(out["candidates"]),4)
        with self.assertRaises(ValueError):suggest([{"width_um":2,"wavelength_nm":1550}],1)
        with self.assertRaises(ValueError):suggest([],33)


    def test_vector_local_refinement_is_deterministic_and_new(self):
        bounds=[(0.,1.),(0.,1.)]
        h=[{"x":[.43,.57],"score":.9,"physics_ok":True},
           {"x":[.4,.6],"score":.5,"physics_ok":True},
           {"x":[.45,.58],"score":99.,"physics_ok":False}]
        args=(h,4,bounds,21)
        kw={"local_center":[.43,.57],"local_radius":.035}
        a=suggest_vectors(*args,**kw)
        self.assertEqual(a,suggest_vectors(*args,**kw))
        self.assertTrue(a)
        for p in a:
            self.assertTrue(all(abs(c-x)<=.035+1e-6 for c,x in zip(kw["local_center"],p["x"])))
            self.assertNotIn(p["x"],[z["x"] for z in h])
        self.assertTrue(any(any(abs(v*20-round(v*20))>1e-5 for v in p["x"]) for p in a))

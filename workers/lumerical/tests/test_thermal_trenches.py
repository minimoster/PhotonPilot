"""Offline analytic-demo (demo_only) thermal control, independent of B6."""

import unittest
from unittest.mock import patch

from photonpilot_worker.solvers import l1_fdms


class ThermalTrenches(unittest.TestCase):
    def test_fixed_pitch_air_trenches(self):
        try:
            l1_fdms.deps()
        except l1_fdms.DependencyMissing as exc:
            self.skipTest(f"NumPy and SciPy required: {exc}")

        for trench, expected_ratio, expected_mw in [(0., 0.164, 17.), (2., 0.0132, 7.)]:
            with self.subTest(trench_um=trench):
                # thermal uses 6 + max(0, trench_width) um of lateral padding.
                # Override only that term and bypass the production result cache.
                def padded_max(*args):
                    return 20. if args == (0., trench) else max(*args)

                with patch.object(l1_fdms, "max", padded_max, create=True):
                    data = l1_fdms.thermal.__wrapped__(
                        1.5, 200., pitch=8., step=.25, trench_width=trench, return_field=True
                    )
                self.assertAlmostEqual(data["x_m"][-1] * 1e6 + .125, 4 + 26)
                hot = data["delta_t_core_k"]
                adjacent = data["delta_t_adjacent_k"]
                self.assertGreater(hot, adjacent)
                self.assertGreater(adjacent, 0.)
                ratio = adjacent / hot
                self.assertAlmostEqual(data["crosstalk_ratio"], ratio)
                if trench:
                    self.assertLess(ratio, .036)
                else:
                    self.assertGreater(ratio, .036)
                self.assertAlmostEqual(ratio, expected_ratio, delta=.1 * expected_ratio)
                pi_rise = 1.55 / (2 * 1.86e-4 * 200)
                power = data["heater_power_mw"] * pi_rise / (hot - adjacent)
                self.assertAlmostEqual(data["p_pi_mw"], power)
                self.assertAlmostEqual(power, expected_mw, delta=.1 * expected_mw)
                self.assertLess(power, 23.)

import unittest

import numpy as np

from rea_audio import master, synth


class MasterTest(unittest.TestCase):
    def test_reaches_loudness_and_moves_balance(self):
        rng = np.random.default_rng(1)
        dull = np.stack([synth.spectral_filter(rng.normal(0, 0.1, 4 * synth.SR), high=3000)] * 2)
        bright = rng.normal(0, 0.1, 4 * synth.SR)
        goal = {"spectrum": master.spectrum(bright).tolist(), "lufs": -10.0}
        out, info = master.apply(dull, goal)
        self.assertAlmostEqual(info["lufs"], -10.0, delta=0.6)
        before = np.abs(master.spectrum(dull.mean(0)) - goal["spectrum"]).mean()
        after = np.abs(master.spectrum(out.mean(0)) - goal["spectrum"]).mean()
        self.assertLess(after, before)
        self.assertLessEqual(max(info["eq"]), master.LIFT_LIMIT_DB)
        self.assertLessEqual(np.abs(out).max(), master.CEILING + 1e-6)

    def test_width_moves_toward_the_reference(self):
        rng = np.random.default_rng(2)
        mid, side = rng.normal(0, 0.1, 4 * synth.SR), rng.normal(0, 0.1, 4 * synth.SR)
        wide, narrow = np.stack([mid + side, mid - side]), np.stack([mid + .6 * side, mid - .6 * side])
        out, _ = master.apply(wide, {"spectrum": None, "width": master.width(narrow).tolist(), "lufs": -14.0})
        self.assertLess(np.abs(master.width(out) - master.width(narrow))[5:].mean(), 0.5)


if __name__ == "__main__":
    unittest.main()

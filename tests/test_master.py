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
        self.assertLessEqual(np.abs(out).max(), master.CEILING + 1e-6)


if __name__ == "__main__":
    unittest.main()

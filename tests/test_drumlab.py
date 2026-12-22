import unittest

import numpy as np

from rea_audio import drumlab, synth


class DrumLabTest(unittest.TestCase):
    def test_fit_finds_a_kick_it_could_make(self):
        made = {"tune": 52.0, "punch": 1.6, "sweep": 30.0, "hold": 0.04, "decay": 9.0, "drive": 3.0,
                "click": 0.4, "click_tone": 4000.0, "click_decay": 300.0, "length": 0.4}
        target = drumlab.print_of("kick", made)
        far = drumlab.distance(drumlab.print_of("kick", {}), target)
        _, near = drumlab.fit("kick", target, rounds=120, restarts=2)
        self.assertLess(near, far / 2)

    def test_bus_matches_punch(self):
        rng = np.random.default_rng(0)
        ours = rng.normal(0, 1, synth.SR) * np.exp(-(np.arange(synth.SR) % 11025) / 800)
        theirs = drumlab.clip(ours, 4.0)  # the same hits, mastered harder
        bus = drumlab.fit_bus(ours, theirs)
        self.assertAlmostEqual(drumlab.crest(drumlab.apply_bus(ours, bus)), drumlab.crest(theirs), delta=0.5)


if __name__ == "__main__":
    unittest.main()

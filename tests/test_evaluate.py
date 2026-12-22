import tempfile
import unittest
from pathlib import Path

import numpy as np

import rea_audio
from rea_audio import compose, evaluate, synth


class EvaluateTest(unittest.TestCase):
    def test_keys_are_read_however_they_are_written(self):
        for text, key in (("F# minor", (6, "minor")), ("Gb maj", (6, "major")), ("Ebm", (3, "minor")), ("C", (0, "major")),
                          ("a minor", (9, "minor")), ("F#-minor", (6, "minor")), ("A:min", (9, "minor")), ("Cb major", (11, "major")), ("unknown", None), ("", None)):
            self.assertEqual(evaluate.read_key(text), key, text)

    def test_each_note_is_matched_once(self):
        self.assertEqual(evaluate.match([1.0, 2.0], [1.01, 1.02, 2.2]), (1, 2, 3))

    def test_labelled_recordings(self):
        plan = compose.random_plan(np.random.default_rng(3))
        plan["sections"] = plan["sections"][:2]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "labels").mkdir()
            synth.write_wav(d / "a.wav", compose.render(compose.arrange(plan, "house", seed=1), 124, "house", seed=1)[:, :synth.SR * 40])
            (d / "labels" / "a.bpm").write_text("124.0\n")
            (d / "labels" / "a.beats").write_text("time,beat\n" + "\n".join(f"{i * 60 / 124:.3f} {i % 4 + 1}" for i in range(48)))
            row = evaluate.run_dataset(d, jobs=1)[0]
            self.assertTrue(row["tempo"])
            self.assertAlmostEqual(rea_audio.decompose(d / "a.wav")["music"]["tempo"]["bpm"], 124, delta=0.3)
            self.assertGreater(row["beats"], 0.9)
            self.assertIn("100.0%", evaluate.dataset_markdown([row], "x"))
            self.assertAlmostEqual(rea_audio.decompose(d / "a.wav")["music"]["tempo"]["bpm"], 124, delta=1)

    def test_bars_start_where_layers_enter(self):
        """Four identical kicks give no accent, so beat one has to come from the arrangement, also when its pads fade in (melodic)."""
        right = 0
        with tempfile.TemporaryDirectory() as d:
            for style, seed in [("techno", s) for s in range(3000, 3016, 4)] + [("melodic", 10000), ("melodic", 10015)]:
                path = Path(d) / f"{seed}.wav"
                evaluate._note_track(path, seed, style, 60)
                music = rea_audio.decompose(path)["music"]
                bar = 240 / round(music["tempo"]["bpm"])
                starts = np.array([b["start"] for b in music["bars"]])
                right += abs(np.median((starts + bar / 2) % bar - bar / 2)) < bar / 16
        self.assertGreaterEqual(right, 5)


if __name__ == "__main__":
    unittest.main()

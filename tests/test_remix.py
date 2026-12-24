import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rea_audio import media, rebuild, remix, replay, synth
from rea_audio.cli import main

from test_rebuild import split


class Remix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        track, layers, beats = split()
        cls.scores = json.loads(json.dumps(rebuild.rebuild(track, layers, beats[:-1], block=8)[0]))
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.out = Path(cls.folder.name)
        (cls.out / "breakdown.json").write_text(json.dumps({"source": {"path": "track.wav"}, "music": {
            "beats": beats[:-1].tolist(), "downbeat_phase": 0, "key": {"tonic": "A", "mode": "minor"}}}))
        (cls.out / "replay.json").write_text(json.dumps({"measured": cls.scores}))

    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(io.StringIO()):
            code = main(["remix", str(self.out), *args])
        return code, said.getvalue().split()

    def test_the_file_has_the_new_tempo_and_only_the_layers_asked_for(self):
        code, said = self.run_cli("--tempo", "100", "--without", "drums", "voice", "melody")
        self.assertEqual((code, said), (0, [str(self.out / "remix.wav")]))
        x = media.decode(said[0], synth.SR, 2)
        bass = remix._play(self.scores, 0, 0.6, 0, None, ["bass"])["bass"]
        self.assertAlmostEqual(x.shape[1] / synth.SR, 47 * 0.6, delta=0.7)
        self.assertTrue(np.allclose(x, replay.round_off(bass), atol=1e-3))

    def test_the_kick_moves_and_the_rest_of_the_drums_stay(self):
        drums = remix._move(self.scores[0], 0.6, 0)["drums"]
        lows, hits = list(drums["lows"]), list(drums["hits"])
        remix._rekick(drums, 0.6, 0, "x.....x...x.....")
        kick = max(lows, key=lambda hit: hit[2])[1]
        steps = lambda lows, kicks: {round(t / 0.15) for t, body, strength, *_ in lows if strength > 1 and (body == kick) == kicks}
        beats = {s // 4 for s in steps(lows, True)}
        self.assertEqual(steps(drums["lows"], True), {s for b in beats for s in range(4 * b, 4 * b + 4) if s % 16 in (0, 6, 10)})
        self.assertTrue({50, 62} <= steps(drums["lows"], False))  # a softer drum, off the beat
        claps = lambda hits: {(round(t, 3), s[0]) for t, *struck in hits for s in struck if round(t / 0.15) % 8 == 4}
        shared = {sound for _, sound in claps(hits)} & {sound for _, sound in claps(drums["hits"])}
        self.assertTrue(shared)
        for sound in shared:
            self.assertEqual({c for c in claps(hits) if c[1] == sound}, {c for c in claps(drums["hits"]) if c[1] == sound})

    def test_key_moves_the_notes_and_not_the_drums(self):
        before = self.scores[1]
        after = remix._move(before, 0.6, 3)
        self.assertEqual([n[2] for n in after["melody"]["notes"]], [n[2] + 3 for n in before["melody"]["notes"]])
        self.assertEqual([n[3] for n in after["bass"]["events"]], [n[3] + 3 for n in before["bass"]["events"]])
        self.assertEqual([h[1:] for h in after["drums"]["lows"]], [h[1:] for h in before["drums"]["lows"]])
        phrases = zip(after["voice"]["phrases"], before["voice"]["phrases"])
        for new, old in phrases:  # as much longer as a beat is
            self.assertAlmostEqual(sum(new["breath"]["gaps"]) / sum(old["breath"]["gaps"]), 0.6 * 124 / 60, delta=0.02)

    def test_a_key_by_name_goes_the_short_way(self):
        music = {"key": {"tonic": "A", "mode": "minor"}}
        for text, shift in (("-3", -3), ("F# minor", -3), ("C minor", 3), ("A minor", 0), ("D minor", 5)):
            self.assertEqual(remix._shift(text, music), shift, text)

    def test_borrowed_drums_rest_where_ours_rest(self):
        n, beat = 32 * synth.SR, 0.5
        noise = np.random.default_rng(0).normal(0, 0.1, (2, n)).astype(np.float32)
        ours = noise * ((np.arange(n) // (2 * synth.SR)) % 4 != 1)  # each fourth bar, from the second, is a break
        made = remix._borrow(ours, 3 * noise, 0, 0, beat)
        level = np.sqrt((made.reshape(2, 16, -1) ** 2).mean((0, 2)))
        self.assertTrue((level[1::4] < 0.01).all())
        self.assertTrue(np.allclose(np.delete(level, np.s_[1::4]), 0.1, atol=0.01))

    def test_it_says_what_it_cannot_do(self):
        for args in ((), ("--key", "A major"), ("--key", "20"), ("--kick", "boom"), ("--tempo", "20")):
            self.assertNotEqual(self.run_cli(*args)[0], 0, args)


if __name__ == "__main__":
    unittest.main()

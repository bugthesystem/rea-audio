import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rea_audio import compose, media, rebuild, synth
from rea_audio.cli import main
from rea_audio.rebuild import ear

PARTS = {"drums": {"kick", "clap", "hat", "open_hat"}, "bass": {"bass"}}
TEMPO = 124.0


def sing(size):
    """A voice with vibrato, a second long, every other second."""
    t = np.arange(size) / synth.SR
    turns = np.cumsum(220 * 2 ** (0.04 * np.sin(2 * np.pi * 5 * t))) / synth.SR
    on = np.clip(np.minimum(t % 2, 1 - t % 2) * 20, 0, 1)
    return (0.1 * on * sum(np.sin(2 * np.pi * k * turns) / k for k in range(1, 13)) * np.ones((2, 1))).astype(np.float32)


def split(bars=12, seed=3):
    """A short synthesized track with a voice, its drums, bass and voice, and its beats."""
    plan = {"key": 9, "mode": "minor", "meter": 4, "sections": [
        {"label": "A", "energy": 0.8, "chords": [compose.parse_chord(c) for c in ("Am", "F", "C", "G")] * (bars // 4)}]}
    notes = compose.arrange(plan, "techno", seed=seed)
    beats = np.arange(4 * bars + 1) * 60 / TEMPO
    size = int(beats[-1] * synth.SR)

    def sound(notes):
        x = np.zeros((2, size), np.float32)
        audio = compose.render(notes, TEMPO, "techno", seed=seed)[:, :size] / 3 if notes else x
        x[:, :audio.shape[1]] = audio
        return x
    layers = {**{name: sound([n for n in notes if n["part"] in parts]) for name, parts in PARTS.items()}, "voice": sing(size)}
    return sum(layers.values()) + sound([n for n in notes if n["part"] not in set().union(*PARTS.values())]), layers, beats


class Rebuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.track, cls.layers, cls.beats = split()
        cls.scores, cls.played, cls.rest = rebuild.rebuild(cls.track, cls.layers, cls.beats[:-1], block=8)
        cls.silence = {name: np.zeros_like(x) for name, x in cls.layers.items()}

    def test_every_layer_sounds_closer_than_noise(self):
        floor = ear.floors(self.track)
        self.assertGreater(ear.closeness(self.track, sum(self.played.values()), floor), 80)
        for name, x in {**self.layers, "melody": self.rest}.items():
            close, noise = ear.closeness(x, self.played[name], floor), ear.closeness(x, ear.noise(x, self.beats), floor)
            self.assertGreater(close, max(60, noise + 5), name)

    def test_ear_and_noise_mean_what_they_say(self):
        x = self.layers["drums"]
        floor, noise = ear.floors(x), ear.noise(x, self.beats)
        self.assertEqual(ear.closeness(x, x, floor), 100)
        self.assertEqual(ear.closeness(x, 0 * x, floor), 0)
        self.assertLess(ear.closeness(x, np.roll(x, synth.SR // 8, 1), floor), 60)
        self.assertAlmostEqual(noise.std() / x.std(), 1, delta=0.1)

    def test_a_score_holds_numbers_not_audio(self):
        self.assertEqual(len(self.scores), 3)
        self.assertLess(len(json.dumps(self.scores)), self.track.size)  # a byte for two samples
        a, b = (rebuild.play(block, 4 * synth.SR) for block in (self.scores[0], json.loads(json.dumps(self.scores[0]))))
        for name in rebuild.LAYERS:
            self.assertTrue(np.array_equal(a[name], b[name]), name)

    def test_low_waves_add_up_as_they_did(self):
        def lows(x):
            z = np.fft.rfft(x.mean(0))
            return z[(f > 30) & (f < 150)]
        f = np.fft.rfftfreq(self.track.shape[1], 1 / synth.SR)
        track, made = lows(self.track), lows(sum(self.played.values()))
        self.assertLess((np.abs(track - made) ** 2).sum(), 0.2 * (np.abs(track) ** 2).sum())

    def test_what_a_layer_cannot_play_goes_to_the_melody(self):
        x = np.random.default_rng(0).normal(0, 0.1, (2, 2 * synth.SR)).astype(np.float32)
        t = np.arange(x.shape[1]) / synth.SR
        tone = (0.2 * np.sin(2 * np.pi * 1000 * t) * np.ones((2, 1))).astype(np.float32)
        inner = np.s_[:, 4096:-4096]
        self.assertLess(np.abs(rebuild.missing(x, x)).max(), 0.01)
        self.assertLess((rebuild.missing(x + tone, x) - tone)[inner].std(), 0.5 * tone.std())

    def test_a_long_tone_among_the_drums_is_not_lost(self):
        t = np.arange(self.track.shape[1]) / synth.SR
        tone = (0.1 * np.sin(2 * np.pi * 1000 * t) * np.ones((2, 1))).astype(np.float32)
        layers, n = {**self.silence, "drums": self.layers["drums"] + tone}, 8 * synth.SR
        score = rebuild.measure(layers["drums"][:, :n], {k: x[:, :n] for k, x in layers.items()}, np.arange(17) / 2)[0]
        self.assertGreater((sum(rebuild.play(score, n).values()) * tone[:, :n]).sum(), 0.5 * (tone[:, :n] ** 2).sum())

    def test_every_engine_plays_tones_and_noise(self):
        n, both = 4 * synth.SR, np.ones((2, 1), np.float32)
        t, f = np.arange(n) / synth.SR, np.fft.rfftfreq(n, 1 / synth.SR)
        noise = np.random.default_rng(0).normal(0, 0.1, (2, n)).astype(np.float32)
        hats = noise * np.exp(-(t % 0.5) * 30).astype(np.float32)
        chord = 0.1 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 660 * t + 2)).astype(np.float32) * both
        saw = 0.1 * sum(np.sin(2 * np.pi * 55 * k * t) / k for k in range(1, 60)).astype(np.float32) * (t % 1 < 0.8) * both
        play = lambda name, x: rebuild.LAYERS[name].play(rebuild.LAYERS[name].measure(x, np.arange(9) / 2), n)
        highs = lambda x: np.linalg.norm(np.fft.rfft(x[0])[f > 600])
        for name, x in (("drums", hats), ("voice", noise), ("melody", noise), ("bass", saw)):
            self.assertAlmostEqual(highs(play(name, x)) / highs(x), 1, delta=0.2, msg=name)
        for name in ("voice", "melody"):
            self.assertGreater(np.corrcoef(play(name, chord)[0], chord[0])[0, 1], 0.9, name)  # phases too

    def test_the_tone_of_a_block_is_matched(self):
        self.assertTrue(np.allclose(rebuild._tone(self.track, self.track / 2), 6))
        flat, louder = (rebuild.play({**self.scores[0], "tone": [db] * 25}, 4 * synth.SR)["drums"] for db in (0, 6))
        self.assertAlmostEqual(louder.std() / flat.std(), 2, delta=0.01)

    def test_blocks_join_without_a_gap(self):
        tone = np.sin(2 * np.pi * 55 * np.arange(self.track.shape[1]) / synth.SR)
        x = np.stack([tone, tone]).astype(np.float32) * 0.3
        y = sum(rebuild.rebuild(x, {**self.silence, "bass": x}, self.beats[:-1], block=8)[1].values())[0]
        level = np.sqrt(np.convolve(y ** 2, np.ones(1024) / 1024, "same"))[synth.SR:-synth.SR]
        self.assertGreater(level.min(), 0.5 * np.median(level))

    def test_late_first_beat_and_downbeat(self):
        x = np.pad(self.layers["drums"], ((0, 0), (synth.SR // 5, 0)))
        layers = {**{name: np.zeros_like(x) for name in self.silence}, "drums": x}
        scores, played, _ = rebuild.rebuild(x, layers, self.beats[:-1] + 0.2, phase=1, block=8)
        self.assertGreater(ear.closeness(x, played["drums"], ear.floors(x)), 60)
        self.assertAlmostEqual(scores[1]["start"], self.beats[16] + 0.2, places=3)  # a beat before the downbeat

    def test_a_very_quiet_track_keeps_its_bass(self):
        layers = {name: x * 0.01 for name, x in self.layers.items()}
        played = rebuild.rebuild(self.track * 0.01, layers, self.beats[:-1])[1]
        self.assertAlmostEqual(played["bass"].std() / layers["bass"].std(), 1, delta=0.2)

    def test_silence_stays_silent(self):
        x, layers = np.zeros((2, 4 * synth.SR), np.float32), {name: np.zeros((2, 4 * synth.SR), np.float32) for name in self.layers}
        for name, y in rebuild.play(rebuild.measure(x, layers, np.arange(9) / 2)[0], x.shape[1]).items():
            self.assertLess(np.abs(y).max(), 1e-3, name)

    def test_a_soft_hit_just_before_a_loud_one(self):
        x, r = np.zeros((2, 4 * synth.SR), np.float32), np.random.default_rng(0)
        for t in np.arange(0, 4, 0.25):
            for start, level in ((t, 0.1), (t + 0.19, 0.02)):
                i = int(start * synth.SR)
                burst = level * r.normal(0, 1, (2, 8820)) * np.exp(-np.arange(8820) / 1323)
                x[:, i:i + 8820] += burst[:, :x.shape[1] - i]
        score = rebuild.melody.measure(x, np.arange(9) / 2)
        self.assertGreaterEqual(len(score["strikes"]), 30)
        real, made = (np.sqrt((z.reshape(2, -1, 441) ** 2).mean((0, 2))) for z in (x, rebuild.melody.play(score, x.shape[1])))
        self.assertGreater(np.corrcoef(real, made)[0, 1], 0.7)

    def test_a_kick_roll_and_a_long_boom_keep_their_lows(self):
        t = np.arange(synth.SR * 4) / synth.SR
        fall = lambda t, long: np.sin(2 * np.pi * (50 * t + 4 * (1 - np.exp(-t * 30)))) * np.exp(-t / long) * (t >= 0)
        roll = sum(fall(np.maximum(t - a, 0), 0.4) * (t >= a) * (t < a + 0.125) for a in np.arange(0, 4, 0.125))
        for name, x in (("roll", roll), ("boom", fall(t % 2, 0.8))):
            x = (0.5 * x * np.ones((2, 1))).astype(np.float32)
            made = rebuild.drums.play(rebuild.drums.measure(x, np.arange(9) / 2), x.shape[1])
            self.assertLess(((x - made) ** 2).sum(), 0.2 * (x ** 2).sum(), name)

    def test_strikes_are_hits_not_shimmer(self):
        t, r = np.arange(synth.SR * 4) / synth.SR, np.random.default_rng(0)
        noise = r.normal(0, 0.01, (2, len(t)))
        shimmer = 0.1 * (np.sin(2 * np.pi * 1500 * t) + np.sin(2 * np.pi * 1511 * t))
        clicks = 0.2 * r.normal(0, 1, (2, len(t))) * np.exp(-(t % 0.25) * 88) * (t > 0.25)
        count = lambda x: len(rebuild.melody._find_strikes(x.astype(np.float32))[0])
        self.assertLess(count(noise + shimmer), 15)
        self.assertAlmostEqual(count(noise + clicks), 15, delta=3)

    def test_grid_reaches_both_ends(self):
        beats, phase = rebuild.grid([1.2, 1.7, 2.2, 2.7, 3.2], 5.0, phase=1)
        self.assertLessEqual(beats[0], 0)
        self.assertGreaterEqual(beats[-1], 5)
        self.assertAlmostEqual(beats[phase] % 2, 1.7)

    def test_replay_writes_the_rebuild_and_its_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "stems").mkdir()
            other = self.track - sum(self.layers.values())
            for stem, x in (("drums", self.layers["drums"]), ("bass", self.layers["bass"][:, :-3]), ("vocals", self.layers["voice"]), ("other", other)):
                synth.write_wav(out / "stems" / f"{stem}.wav", x)
            synth.write_wav(out / "track.wav", self.track)
            (out / "breakdown.json").write_text(json.dumps({"source": {"path": str(out / "track.wav")}, "music": {
                "beats": self.beats.tolist(), "downbeat_phase": 0}}))
            with contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["replay", str(out)]), 0)
            self.assertEqual([Path(f).name for f in said.getvalue().split()], ["replay.wav", "turns.wav"])
            saved = json.loads((out / "replay.json").read_text())
            self.assertEqual(list(saved["score"]), ["overall", *rebuild.LAYERS])
            self.assertGreater(saved["score"]["overall"], saved["noise"]["overall"])
            track, made, turns = (media.decode(out / f"{name}.wav", synth.SR, 2) for name in ("track", "replay", "turns"))
            for bar, plays in ((1, track), (5, made), (9, track)):
                here = slice(int(self.beats[4 * bar] * synth.SR), int(self.beats[4 * bar + 4] * synth.SR))
                self.assertTrue(np.allclose(turns[:, here], plays[:, here], atol=1e-4))


if __name__ == "__main__":
    unittest.main()

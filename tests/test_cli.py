import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rea_audio import analyze, compose, midi, package, synth, vary
from rea_audio.cli import main
from rea_audio.media import AnalysisError, decode, probe


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args)


def write_tone(path, seconds=1.0, sr=16000):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sr)
        audio.writeframes(b"\x00\x00" * int(sr * seconds))


def render_plan(path, tempo=110.0, style="synthwave"):
    C = compose.parse_chord
    plan = {"key": 9, "mode": "minor", "meter": 4, "sections": [
        {"label": "A", "energy": 0.3, "chords": [C("Am"), C("F"), C("C"), C("G")] * 2},
        {"label": "B", "energy": 0.85, "chords": [C("F"), C("G"), C("Am"), C("Am")] * 2},
        {"label": "A", "energy": 0.3, "chords": [C("Am"), C("F"), C("C"), C("G")] * 2},
    ]}
    notes = compose.arrange(plan, style, seed=3)
    synth.write_wav(path, compose.render(notes, tempo, style, seed=3))
    return plan, notes


class Theory(unittest.TestCase):
    def test_diatonic_and_remap(self):
        self.assertEqual(compose.diatonic(0, "major")[5], (9, "min"))
        a_minor = [compose.parse_chord(c) for c in ("Am", "F", "C", "G")]
        self.assertEqual([compose.chord_name(*c) for c in compose.remap_mode(a_minor, 9, "minor", 2, "minor")],
                         ["Dm", "A#", "F", "C"])

    def test_voicing_stays_in_range(self):
        previous = None
        for name in ("C", "Am", "F", "G"):
            notes = compose.voice(compose.chord_tones(compose.parse_chord(name), 0, "major", True), previous)
            self.assertTrue(55 <= min(notes) and max(notes) <= 74, notes)
            previous = notes

    def test_camelot(self):
        self.assertEqual(vary.camelot(0, "major"), (8, "B"))
        self.assertEqual(vary.camelot(9, "minor"), (8, "A"))
        self.assertEqual(vary.camelot(7, "major"), (9, "B"))

    def test_parse_key_accepts_flats(self):
        self.assertEqual(vary.parse_key("Eb major"), (3, "major"))
        with self.assertRaises(AnalysisError):
            vary.parse_key("H minor")


class Rendering(unittest.TestCase):
    def test_midi_header_and_tracks(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = [{"part": "bass", "note": 45, "start": 0, "length": 1, "velocity": 0.8},
                     {"part": "kick", "note": 0, "start": 0, "length": 0.25, "velocity": 1.0}]
            path = Path(tmp) / "t.mid"
            midi.write(path, notes, 120)
            data = path.read_bytes()
            self.assertEqual(data[:4], b"MThd")
            self.assertEqual(int.from_bytes(data[10:12], "big"), 3)  # conductor, bass, drums

    def test_render_is_deterministic_and_bounded(self):
        plan = compose.random_plan(np.random.default_rng(4))
        a = compose.render(compose.arrange(plan, "lofi", seed=2), 80, "lofi", seed=2)
        b = compose.render(compose.arrange(plan, "lofi", seed=2), 80, "lofi", seed=2)
        self.assertTrue(np.array_equal(a, b))
        self.assertLessEqual(float(np.abs(a).max()), 1.0)


class Analysis(unittest.TestCase):
    def test_finds_tempo_key_and_form_of_a_known_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "known.wav"
            render_plan(path, tempo=110.0)
            r = analyze.analyze(decode(path, analyze.SR)[0], decode(path, 44100, 2), 44100)
            self.assertAlmostEqual(r["tempo"]["bpm"], 110.0, delta=110 * 0.04)
            self.assertEqual((r["key"]["tonic"], r["key"]["mode"]), ("A", "minor"))
            self.assertGreaterEqual(len(r["sections"]), 2)
            self.assertEqual(max(r["kind"], key=r["kind"].get), "music")

    def test_silence_spans(self):
        y = np.concatenate([np.ones(16000) * 0.5, np.zeros(16000), np.ones(8000) * 0.5]).astype(np.float32)
        self.assertEqual(analyze.silence_spans(y, 16000), [{"start": 1.0, "end": 2.0}])


class Commands(unittest.TestCase):
    def test_decompose_review_vary_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "song.wav", Path(tmp) / "out"
            render_plan(src)
            self.assertEqual(quiet(main, ["decompose", str(src), "-o", str(out), "--no-images"]), 0)
            self.assertTrue((out / "AUDIO.md").read_text().startswith("---\naudiomd:"))
            self.assertEqual(package.check(out), [])
            # A second decompose into the same folder is refused, and the package is untouched.
            before = (out / "breakdown.json").read_text()
            self.assertEqual(quiet(main, ["decompose", str(src), "-o", str(out)]), 1)
            self.assertEqual((out / "breakdown.json").read_text(), before)

            self.assertEqual(quiet(main, ["review", str(out)]), 0)
            answers = json.loads((out / "review_answers.json").read_text())
            answers.update({"tempo": 111, "key": "A minor", "summary": "Synth test piece."})
            answers["sections"][0]["role"] = "intro"
            (out / "review_answers.json").write_text(json.dumps(answers))
            self.assertEqual(quiet(main, ["apply-review", str(out), "--by", "test"]), 0)
            card = (out / "AUDIO.md").read_text()
            self.assertIn("tempo: 111.0", card)
            self.assertIn("agent:test", card)
            self.assertIn("Synth test piece.", card)

            self.assertEqual(quiet(main, ["replay", str(out)]), 0)
            duration = json.loads((out / "breakdown.json").read_text())["source"]["duration"]
            for name in ("replay.wav", "overlay.wav"):
                with wave.open(str(out / name)) as w:
                    self.assertAlmostEqual(w.getnframes() / w.getframerate(), duration, delta=0.1)
            scored = json.loads((out / "replay.json").read_text())["score"]
            self.assertGreater(scored["harmony"], 60)
            self.assertGreater(scored["overall"], 40)

            self.assertEqual(quiet(main, ["vary", str(out), "--style", "house", "-n", "1"]), 0)
            made = list((out / "variations").glob("*/variation.json"))
            self.assertEqual(len(made), 1)
            info = json.loads(made[0].read_text())
            self.assertEqual((info["style"], info["key"], info["mode"]), ("house", 9, "minor"))
            self.assertTrue(Path(info["wav"]).exists())

    def test_bad_review_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "song.wav", Path(tmp) / "out"
            render_plan(src)
            quiet(main, ["decompose", str(src), "-o", str(out), "--no-images"])
            quiet(main, ["review", str(out)])
            self.assertEqual(quiet(main, ["apply-review", str(out)]), 1)  # still blank
            (out / "review_answers.json").write_text(json.dumps({"key": "Bb minor", "tempo": "fast"}))
            self.assertEqual(quiet(main, ["apply-review", str(out)]), 1)

    def test_blend_two_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            outs = []
            for i, tempo in enumerate((100.0, 120.0)):
                src, out = Path(tmp) / f"s{i}.wav", Path(tmp) / f"pkg{i}"
                render_plan(src, tempo=tempo)
                quiet(main, ["decompose", str(src), "-o", str(out), "--no-images"])
                outs.append(str(out))
            blend_dir = Path(tmp) / "blend"
            self.assertEqual(quiet(main, ["blend", *outs, "--form", "1", "--tempo-from", "2", "--key", "D minor",
                                          "--style", "house", "-o", str(blend_dir)]), 0)
            info = json.loads(next(blend_dir.glob("*/variation.json")).read_text())
            self.assertEqual((info["key"], info["mode"]), (2, "minor"))
            self.assertEqual(info["blend"]["form"], "pkg0")
            self.assertEqual(info["blend"]["tempo"], "pkg1")
            self.assertEqual(quiet(main, ["blend", outs[0], "-o", str(Path(tmp) / "one")]), 1)

    def test_diverge_reshapes_but_keeps_ends(self):
        plan = compose.random_plan(np.random.default_rng(11))
        plan["tempo"] = 124.0
        close = vary.realize(plan, {"seed": 3, "style": "techno", "diverge": 0.0})
        far = vary.realize(plan, {"seed": 3, "style": "techno", "diverge": 1.0})
        self.assertEqual([len(s["chords"]) for s in close["sections"]], [len(s["chords"]) for s in plan["sections"]])
        self.assertEqual((close["key"], close["changes"]), (plan["key"], []))
        self.assertNotEqual(far["mode"], plan["mode"])
        self.assertEqual(far["sections"][0]["label"], plan["sections"][0]["label"])
        self.assertEqual(far["sections"][-1]["label"], plan["sections"][-1]["label"])
        for s in far["sections"]:
            self.assertLessEqual(sum(1 for o in far["sections"] if o["label"] == s["label"]),
                                 sum(1 for o in plan["sections"] if o["label"] == s["label"]) + 2)

    def test_playlist_from_scratch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pl"
            with patch.object(compose, "FORMS", [[("A", 4, .4), ("B", 4, .8)]]):
                self.assertEqual(quiet(main, ["playlist", "-o", str(out), "-n", "3"]), 0)
            lines = (out / "playlist.m3u").read_text().splitlines()
            self.assertEqual(lines[0], "#EXTM3U")
            self.assertEqual(sum(1 for l in lines if l.endswith(".wav")), 3)

    def test_missing_input_and_silence(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AnalysisError):
                probe(Path(tmp) / "missing.wav")
            silent, out = Path(tmp) / "silent.wav", Path(tmp) / "out"
            write_tone(silent, 3.0)
            self.assertEqual(quiet(main, ["decompose", str(silent), "-o", str(out), "--no-images"]), 0)
            self.assertEqual(package.check(out), [])

    def test_missing_ffmpeg_is_reported(self):
        with patch("rea_audio.media.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(AnalysisError, "ffmpeg not found"):
                decode(Path("audio.wav"), 22050)


if __name__ == "__main__":
    unittest.main()

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from rea_audio.cli import AnalysisError, main, measure
from rea_audio.reconstruct import PlanError, make_plan, render, source_duration


class ReconstructionTests(unittest.TestCase):
    def test_plan_uses_review_tracks_and_requires_new_assets(self):
        plan = make_plan({
            "duration": 8, "sha256": "source-hash",
            "review": {"tracks": [
                {"description": "Voice", "start": 1, "duration": 3},
                {"description": "Music", "start": 0, "duration": 8},
            ]},
        })
        self.assertEqual(plan["source_sha256"], "source-hash")
        self.assertEqual([x["file"] for x in plan["tracks"]], ["", ""])
        self.assertEqual(plan["tracks"][0]["start"], 1)

    def test_invalid_timing_and_missing_assets_are_errors(self):
        with self.assertRaises(PlanError):
            make_plan({"duration": 2, "review": {"tracks": [{"start": 1, "duration": 2}]}})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps(make_plan({"duration": 2})), encoding="utf-8")
            with self.assertRaisesRegex(PlanError, "needs an audio file"):
                render(path, Path(directory) / "output.wav")

    def test_render_builds_timed_mix_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "voice.wav").write_bytes(b"fixture")
            plan = {"version": 1, "duration": 5, "tracks": [
                {"file": "voice.wav", "start": 1.5, "duration": 2,
                 "source_offset": 0.25, "gain_db": -3},
            ]}
            path = directory / "plan.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            output = directory / "render.wav"
            with patch("rea_audio.reconstruct.source_duration", return_value=3), \
                 patch("rea_audio.reconstruct.subprocess.run") as run:
                def fake_ffmpeg(args, **kwargs):
                    Path(args[-1]).write_bytes(b"rendered")
                    return subprocess.CompletedProcess(args, 0, "", "")
                run.side_effect = fake_ffmpeg
                render(path, output)
                command = run.call_args.args[0]
            self.assertEqual(output.read_bytes(), b"rendered")
            self.assertIn("adelay=72000S:all=1", command[command.index("-filter_complex") + 1])
            with self.assertRaisesRegex(PlanError, "already exists"):
                render(path, output)
            self.assertEqual(output.read_bytes(), b"rendered")

    def test_short_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "clip.wav").write_bytes(b"fixture")
            path = directory / "plan.json"
            path.write_text(json.dumps({"version": 1, "duration": 5, "tracks": [{
                "file": "clip.wav", "start": 0, "duration": 3,
            }]}), encoding="utf-8")
            with patch("rea_audio.reconstruct.source_duration", return_value=2):
                with self.assertRaisesRegex(PlanError, "beyond its source"):
                    render(path, directory / "mix.wav")

    def test_source_duration_falls_back_to_container(self):
        data = {"streams": [{"duration": "N/A"}], "format": {"duration": "3.5"}}
        result = subprocess.CompletedProcess(["ffprobe"], 0, json.dumps(data), "")
        with patch("rea_audio.reconstruct.subprocess.run", return_value=result):
            self.assertEqual(source_duration(Path("audio.mp3")), 3.5)

    def test_nonfinite_window_is_rejected(self):
        with self.assertRaises(AnalysisError):
            measure(Path("unused"), float("nan"))

    def test_missing_ffprobe_does_not_create_package(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.wav"
            source.touch()
            output = Path(directory) / "package"
            with patch("rea_audio.cli.probe", side_effect=AnalysisError("no ffprobe")):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(["decompose", str(source), "-o", str(output)]), 1)
            self.assertFalse(output.exists())

    def test_decompose_includes_review_transcript_and_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "audio.wav"
            source.write_bytes(b"fixture")
            review = root / "review.json"
            review.write_text(json.dumps({"tracks": [{
                "description": "Replacement voice", "start": 0.5, "duration": 1,
            }]}), encoding="utf-8")
            transcript = {"segments": [{"start": 0.5, "end": 1.0, "text": "Hello."}]}
            output = root / "package"
            with patch("rea_audio.cli.probe", return_value=({"codec_name": "pcm"}, {})), \
                 patch("rea_audio.cli.measure", return_value=([(0, 2, 0, 0)], 2, 0, 0)), \
                 patch("rea_audio.acoustics.transcribe", return_value=transcript):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = main(["decompose", str(source), "-o", str(output),
                                   "--review", str(review), "--transcribe"])
            self.assertEqual(result, 0)
            self.assertIn("Hello.", (output / "AUDIO.md").read_text(encoding="utf-8"))
            analysis = json.loads((output / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(analysis["transcript"], transcript)
            plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["tracks"][0]["description"], "Replacement voice")
            self.assertEqual(plan["tracks"][0]["file"], "")

    def test_transcription_requests_word_timestamps(self):
        from rea_audio.acoustics import transcribe
        word = types.SimpleNamespace(start=0.1, end=0.3, word=" hello", probability=0.9)
        segment = types.SimpleNamespace(start=0.1, end=0.3, text=" hello",
                                        avg_logprob=-0.2, words=[word])
        info = types.SimpleNamespace(language="en", language_probability=0.9, duration=1)
        model = unittest.mock.Mock()
        model.transcribe.return_value = (iter([segment]), info)
        module = types.SimpleNamespace(WhisperModel=lambda *args, **kwargs: model)
        with patch.dict(sys.modules, {"faster_whisper": module}):
            transcript = transcribe("audio.wav")
        self.assertTrue(model.transcribe.call_args.kwargs["word_timestamps"])
        self.assertEqual(transcript["segments"][0]["words"][0]["text"], "hello")


if __name__ == "__main__":
    unittest.main()

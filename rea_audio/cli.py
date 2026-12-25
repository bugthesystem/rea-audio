"""rea-audio command line."""

import argparse
import os
import sys
import json
import shutil
from pathlib import Path

from . import __version__
from .media import AnalysisError


def _log(message):
    print(f"· {message}", file=sys.stderr)


def cmd_decompose(args):
    from . import pipeline
    out = args.output or Path("out") / Path(args.audio).stem
    adapters = [name for name in pipeline.ADAPTERS if getattr(args, name)]
    breakdown = pipeline.decompose(args.audio, out, window=args.window, adapters=adapters, images=not args.no_images,
                                   language=args.language, hf_token=os.environ.get("HF_TOKEN"), log=_log)
    print(pipeline.summary(breakdown))
    print(f"\nWrote {out}/AUDIO.md")


def cmd_summary(args):
    from . import pipeline
    print(pipeline.summary(pipeline.load(args.out)))


def cmd_review(args):
    from . import review
    tasks, answers = review.prepare(args.out)
    print(f"Wrote {tasks} and {answers}")


def cmd_apply_review(args):
    from . import review
    changes = review.apply(args.out, args.by)
    print("\n".join(changes) if changes else "Merged; no tool values changed.")
    print(f"Rewrote {args.out}/AUDIO.md, audio/ and report.md")


def cmd_vary(args):
    from . import vary
    made = vary.vary(args.out, count=args.count, styles=args.style, key=args.key, tempo=args.tempo, reharm=args.reharm,
                     flip=args.flip_mode, seed=args.seed, mp3=args.mp3, diverge=args.diverge, log=_log)
    for info in made:
        print(f"{info['folder']}/{info['name']}.wav  {info['style']} · {vary.key_name(info['key'], info['mode'])} · {info['tempo']:.0f} BPM")


def cmd_playlist(args):
    from . import vary
    out = args.output or Path("out") / "playlist"
    ordered = vary.playlist(args.sources, out, count=args.count, seed=args.seed, mix=args.mix, mp3=args.mp3,
                            styles=args.style, flow=args.flow, diverge=args.diverge, log=_log)
    for i, t in enumerate(ordered, 1):
        number, letter = vary.camelot(t["key"], t["mode"])
        print(f"{i:2d}. {t['name']:<18} {vary.key_name(t['key'], t['mode']):<10} {number}{letter:<2} {t['tempo']:.0f} BPM")
    print(f"\nWrote {out}/playlist.m3u and {out}/PLAYLIST.md" + (f" and {out}/mix.wav" if args.mix else ""))


def cmd_revise(args):
    from . import engines, master, media, revise, synth
    engines.load_env()
    audio, out = Path(args.audio), Path(args.output or Path("out") / "revise" / Path(args.audio).stem)
    total = revise.length_ms(audio)
    styles = [s.strip() for s in (args.styles or "").split(",") if s.strip()]
    if args.stems:
        plan, made = "stems", 0
    elif args.redo:
        a, _, b = args.redo.partition("-")
        start, end = int(revise.seconds(a) * 1000), int(revise.seconds(b) * 1000)
        plan, made = revise.redo_plan("<song id after upload>", total, start, end, styles or ["same sound"], args.text), total
    elif styles:
        plan, made = revise.take_plan("<song id after upload>", total, styles, args.strength), total
    else:
        raise AnalysisError("say what to do: --redo 1:30-2:10, --styles for a new take, or --stems")
    price = revise.cost(0 if args.stems else total / 60000, (total if args.stems else made) / 60000)
    print(f"{audio.name}: {total / 1000:.0f} s · {'stems' if args.stems else 'upload, then ' + ('redo' if args.redo else 'new take')}")
    if plan != "stems":
        print(json.dumps(plan, indent=1))
    print(f"estimated cost: about ${price['usd_estimate']:.2f} ({price['minutes']} min billed at $0.60/min; on a plan, credits)")
    if not args.send:
        print("dry run: nothing sent. Add --send to do it (needs ELEVENLABS_API_KEY; upload only audio you own).")
        return
    out.mkdir(parents=True, exist_ok=True)
    if args.stems:
        for path in revise.stems(audio, out / "stems"):
            print(path)
        return
    song_id, _ = revise.upload(audio)
    text = json.dumps(plan).replace("<song id after upload>", song_id)
    (out / "request.json").write_text(text + "\n", encoding="utf-8")
    revise.send(json.loads(text), out / "engine.mp3")
    result = out / f"{audio.stem}-revised.wav"
    goal = master.target([master.profile(p) for p in args.references]) if args.references else None
    stereo = media.decode(out / "engine.mp3", synth.SR, 2)
    if goal:
        stereo, _ = master.apply(stereo, goal)
    synth.write_wav(result, stereo)
    print(result)


def cmd_generate(args):
    from . import engines, genres, master, vary
    engines.load_env()
    if args.style in genres.GENRES:  # a genre is its own plan; references, if given, only guide the master
        key, mode = vary.parse_key(args.key) if args.key else (None, None)
        realized = genres.plan(args.style, seed=args.seed, tempo=args.tempo, key=key, mode=mode)
        goal = (master.target([master.profile(p) for p in args.sources]) if args.sources
                else {"spectrum": None, "lufs": genres.GENRES[args.style]["lufs"]})
        return _engine(args, realized, goal)
    args.sources = _sources(args)
    plan, meta = vary.blend_plan(args.sources, form=args.form, tempo_from=args.tempo_from, key=args.key, seed=args.seed, log=_log)
    spec = {"seed": args.seed, "style": args.style if args.style in vary.STYLES else "techno", "diverge": args.diverge}
    if args.tempo:
        spec["tempo"] = float(args.tempo)
    if args.key:
        spec["key"], spec["mode"] = plan["key"], plan["mode"]
    _engine(args, vary.realize(plan, spec), plan["master"])


def _engine(args, realized, goal):
    """The plan as the engine's request; with --send, the takes made, mastered and scored."""
    from . import engines, master, media, synth, vary
    sections = engines.describe(realized, args.style)
    name = f"{args.engine}-{args.style}-{args.seed}"
    folder = (args.output or Path("out") / "generate") / name
    folder.mkdir(parents=True, exist_ok=True)
    if args.engine == "elevenlabs":
        request = engines.elevenlabs_body(sections, realized, args.style, seed=args.seed)
    else:
        request = engines.acestep_input(sections, realized, args.style)
    (folder / "request.json").write_text(json.dumps(request, indent=1) + "\n", encoding="utf-8")
    price = engines.cost(sections)
    print(f"{folder}/request.json  {args.engine} · {vary.key_name(realized['key'], realized['mode'])} · "
          f"{realized['tempo']:.0f} BPM · {price['minutes']} min")
    for s in sections:
        print(f"  {s['role']:<9} {s['seconds']:5.0f} s  energy {s['energy']:.2f}  {s['chords']}")
    if args.engine != "elevenlabs":
        print("ACE-Step runs locally: pass request.json's tags, lyrics and audio_duration to it, then master the result.")
        return
    print(f"estimated cost: about ${price['usd_estimate']:.2f} (fal's listed $0.60/min; on an ElevenLabs plan, credits)")
    if not args.send:
        print("dry run: nothing sent. Add --send to generate (needs ELEVENLABS_API_KEY).")
        return
    takes = []
    for k in range(args.takes):
        take = folder / f"take{k + 1}"
        take.mkdir(exist_ok=True)
        headers = engines.send_elevenlabs({**request, "seed": args.seed * 100 + k}, take / "engine.mp3")
        (take / "response_headers.json").write_text(json.dumps(headers, indent=1) + "\n", encoding="utf-8")
        audio = media.decode(take / "engine.mp3", synth.SR, 2)
        audio, info = master.apply(audio, goal)
        wav = take / f"{name}.wav"
        synth.write_wav(wav, audio)
        shutil.rmtree(take / "listen", ignore_errors=True)  # from an earlier run
        heard = engines.listen(wav, realized, sections, goal, take / "listen")
        (take / "listen.json").write_text(json.dumps(heard, indent=1) + "\n", encoding="utf-8")
        print(f"{wav}  {info['lufs']} LUFS · listened: {heard['score']}/100 {heard['parts']} · heard {heard['heard']}")
        takes.append((heard["score"], wav))
    best = max(takes)[1]
    (folder / f"{name}.wav").unlink(missing_ok=True)
    shutil.copyfile(best, folder / f"{name}.wav")
    print(f"best take: {best}")


def cmd_learn(args):
    from . import learn
    print(f"learning from {args.source} (up to {args.limit} tracks; measurements only, no audio is reused)")
    made = learn.learn(args.source, limit=args.limit, log=_log)
    print(f"{len(made)} tracks learned; library: {learn.LIBRARY}. Use them with: rea-audio generate --library")


def _sources(args):
    from . import learn
    sources = list(args.sources)
    if args.library and learn.LIBRARY.exists():
        sources += [Path(v["package"]) for v in json.loads(learn.LIBRARY.read_text()).values()
                    if Path(v["package"]) not in sources]
    if len(sources) < 2:
        raise AnalysisError("give two or more package folders, or --library with at least two learned tracks")
    return sources


def cmd_play(args):
    """Every generated track as one playlist, best listening score first; plays them back to back."""
    import subprocess
    tracks = []
    for folder in sorted(Path(args.folder).glob("*")):
        wav = folder / f"{folder.name}.wav"
        if not wav.exists():
            continue
        scores = [json.loads(p.read_text())["score"] for p in folder.glob("**/listen.json")]
        tracks.append((max(scores, default=0.0), wav.resolve()))
    tracks.sort(reverse=True)
    if not tracks:
        print(f"no tracks in {args.folder}; make some with rea-audio generate --send")
        return
    playlist = Path(args.folder) / "playlist.m3u"
    playlist.write_text("#EXTM3U\n" + "".join(f"#EXTINF:-1,{w.parent.name}\n{w}\n" for _, w in tracks), encoding="utf-8")
    print(f"{playlist}: {len(tracks)} tracks")
    if args.list:
        for score, wav in tracks:
            print(f"  {score:5.1f}  {wav.parent.name}")
        return
    try:
        for n, (score, wav) in enumerate(tracks, 1):
            print(f"▶ {n}/{len(tracks)}  {wav.stem}  (listened {score:.0f}/100)  Ctrl-C to stop")
            subprocess.run(["ffplay", "-v", "error", "-nodisp", "-autoexit", str(wav)], check=False)
    except KeyboardInterrupt:
        print("\nstopped")


def cmd_blend(args):
    from . import vary
    out = args.output or Path("out") / "blend"
    for info in vary.blend(args.sources, out, form=args.form, tempo_from=args.tempo_from, key=args.key, tempo=args.tempo,
                           styles=args.style, seed=args.seed, mp3=args.mp3, diverge=args.diverge, log=_log):
        print(f"{info['folder']}/{info['name']}.wav  {info['style']} · {vary.key_name(info['key'], info['mode'])} · "
              f"{info['tempo']:.0f} BPM · {info['seconds']} s")
        for label, name in info["blend"]["progressions"].items():
            print(f"   {label}: chords from {name}")
        print(f"   form from {info['blend']['form']}, tempo from {info['blend']['tempo']}")


def cmd_replay(args):
    from . import replay
    paths, _ = replay.replay(args.out, mp3=args.mp3, log=_log)
    for path in paths:
        print(path)


def cmd_remix(args):
    from . import remix
    if not (args.tempo or args.key or args.kick or args.without or args.drums):
        raise AnalysisError("say what to change: --tempo, --key, --kick, --drums or --without")
    files, tempo, shift = remix.remix(args.out, args.tempo, args.key, args.kick, args.without, args.drums, args.output,
                                      args.mp3, log=_log)
    _log(f"{tempo:g} BPM, {shift:+g} semitones")
    for path in files:
        print(path)


def cmd_export(args):
    from . import export
    folder = export.export(args.out, to=args.output, separate=args.stems, log=_log)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        print(path)


def cmd_eval(args):
    from . import evaluate
    if args.dataset:
        rows = evaluate.run_dataset(args.dataset, limit=args.count, jobs=args.jobs, progress=_log)
        text = evaluate.dataset_markdown(rows, args.dataset.name)
    elif args.notes:
        count, seed = args.count or 18, 900 if args.seed is None else args.seed
        text = evaluate.notes_markdown(evaluate.run_notes(count, seed, jobs=min(args.jobs, 3), progress=_log), count, seed)
    else:
        count, seed = args.count or 30, 2026 if args.seed is None else args.seed
        text = evaluate.results_markdown(evaluate.run(count, seed, jobs=args.jobs, progress=_log), count, seed)
    if args.write:
        Path(args.write).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write).write_text(text, encoding="utf-8")
        print(f"Wrote {args.write}")
    print(text)


def cmd_compare(args):
    from . import compare
    print(compare.compare(args.packages))


def cmd_check(args):
    from . import package
    problems = package.check(args.out)
    for p in problems:
        print(f"✗ {p}")
    if problems:
        raise SystemExit(1)
    print(f"✓ {args.out} is a valid AUDIO.md package")


def parser():
    from .genres import GENRES
    p = argparse.ArgumentParser(prog="rea-audio", description="Break down audio, then make new music on its skeleton.")
    p.add_argument("--version", action="version", version=f"rea-audio {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    co = sub.add_parser("compare", help="two or more breakdowns side by side: drive, movement, bass, width, tone")
    co.add_argument("packages", type=Path, nargs="+", help="package folders, best made with --stems")
    co.set_defaults(run=cmd_compare)

    d = sub.add_parser("decompose", help="measure a file and write its AUDIO.md package")
    d.add_argument("audio", type=Path)
    d.add_argument("-o", "--output", type=Path, help="output folder (default out/<name>)")
    d.add_argument("--window", type=float, default=10.0, help="level window in seconds")
    d.add_argument("--speech", action="store_true", help="transcribe with faster-whisper (pip install 'rea-audio[speech]')")
    d.add_argument("--language", help="speech language code, e.g. en")
    d.add_argument("--diarize", action="store_true", help="who speaks when, pyannote (needs HF_TOKEN)")
    d.add_argument("--events", action="store_true", help="tag sound events with an AudioSet model")
    d.add_argument("--stems", action="store_true", help="separate drums, bass, vocals and other with demucs")
    d.add_argument("--no-images", action="store_true", help="skip waveform.png and spectrogram.png")
    d.set_defaults(run=cmd_decompose)

    s = sub.add_parser("summary", help="print a compact summary of a package")
    s.add_argument("out", type=Path)
    s.set_defaults(run=cmd_summary)

    r = sub.add_parser("review", help="write listening tasks and an answer template")
    r.add_argument("out", type=Path)
    r.set_defaults(run=cmd_review)

    a = sub.add_parser("apply-review", help="merge review_answers.json and rewrite the package")
    a.add_argument("out", type=Path)
    a.add_argument("--by", default="", help="who listened (agent or person)")
    a.set_defaults(run=cmd_apply_review)

    v = sub.add_parser("vary", help="make new music on the package's skeleton")
    v.add_argument("out", type=Path)
    v.add_argument("-n", "--count", type=int, default=3)
    v.add_argument("--style", action="append", help="lofi, house, techno, melodic, synthwave, ambient or trap; repeat for several")
    v.add_argument("--key", help='e.g. "D minor"')
    v.add_argument("--tempo", type=float)
    v.add_argument("--reharm", action="store_true", help="swap some chords for neighbours a third away")
    v.add_argument("--flip-mode", action="store_true", help="major becomes minor and the other way round")
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--mp3", action="store_true", help="also write 256 kb/s MP3s")
    v.add_argument("--diverge", type=float, default=0.0, metavar="0-1",
                    help="how far to move from the source: 0 keeps form/chords/key, 0.5 reshapes the form, 1 flips the mode too")
    v.set_defaults(run=cmd_vary)

    pl = sub.add_parser("playlist", help="variations from one or more packages (or from scratch), ordered to flow")
    pl.add_argument("sources", type=Path, nargs="*", help="package folders; none = write from scratch")
    pl.add_argument("-o", "--output", type=Path, help="output folder (default out/playlist)")
    pl.add_argument("-n", "--count", type=int, default=8)
    pl.add_argument("--seed", type=int, default=1)
    pl.add_argument("--mix", action="store_true", help="also write a continuous crossfaded mix.wav")
    pl.add_argument("--mp3", action="store_true")
    pl.add_argument("--style", action="append", help="only these styles (repeat); default: all")
    pl.add_argument("--flow", choices=["arc", "rise", "fall"], default="arc",
                    help="arc: calm, peak, ease off · rise: calm to intense · fall: intense to calm")
    pl.add_argument("--diverge", type=float, default=0.0, metavar="0-1",
                    help="how far to move from the source: 0 keeps form/chords/key, 0.5 reshapes the form, 1 flips the mode too")
    pl.set_defaults(run=cmd_playlist)

    bl = sub.add_parser("blend", help="one new track from several packages: form, chords and tempo from different sources")
    bl.add_argument("sources", type=Path, nargs="+", help="two or more package folders")
    bl.add_argument("-o", "--output", type=Path, help="output folder (default out/blend)")
    bl.add_argument("--form", type=int, help="which source (1, 2, ...) gives the form and energy curve")
    bl.add_argument("--tempo-from", type=int, help="which source gives the tempo")
    bl.add_argument("--key", help='target key, e.g. "D minor" (default: the form source\'s key)')
    bl.add_argument("--style", action="append", help="one track per style; default: the style that fits the tempo")
    bl.add_argument("--seed", type=int, default=1)
    bl.add_argument("--tempo", type=float, help="BPM of the new track (default: the tempo source, fitted to the style)")
    bl.add_argument("--mp3", action="store_true")
    bl.add_argument("--diverge", type=float, default=0.0, metavar="0-1",
                    help="how far to move from the source: 0 keeps form/chords/key, 0.5 reshapes the form, 1 flips the mode too")
    bl.set_defaults(run=cmd_blend)
    ge = sub.add_parser("generate", help="plan a track from several packages and have a music engine make it "
                                         "(dry run unless --send)")
    ge.add_argument("sources", type=Path, nargs="*", help="package folders (two or more, or use --library)")
    ge.add_argument("--library", action="store_true", help="also draw on every track learned with rea-audio learn")
    ge.add_argument("--engine", choices=("elevenlabs", "acestep"), default="elevenlabs")
    ge.add_argument("--style", choices=("techno", "melodic", "hightech", *GENRES), default="techno",
                    help="the first three are planned from references; the others are genres with their own form and need none")
    ge.add_argument("--takes", type=int, default=1, help="takes to generate; rea-audio listens and keeps the best")
    ge.add_argument("-o", "--output", type=Path, help="output folder (default out/generate)")
    ge.add_argument("--form", type=int, help="which source (1, 2, ...) gives the form and energy curve")
    ge.add_argument("--tempo-from", type=int, help="which source gives the tempo")
    ge.add_argument("--key", help='target key, e.g. "D minor"')
    ge.add_argument("--tempo", type=float, help="BPM of the new track")
    ge.add_argument("--seed", type=int, default=1)
    ge.add_argument("--diverge", type=float, default=0.5, metavar="0-1")
    ge.add_argument("--send", action="store_true", help="really send to the engine (costs money); default is a dry run")
    ge.set_defaults(run=cmd_generate)
    rv = sub.add_parser("revise", help="revise a finished track with ElevenLabs: redo a passage, a new take, or stems "
                                       "(dry run unless --send)")
    rv.add_argument("audio", type=Path)
    rv.add_argument("--redo", metavar="START-END", help="the passage to make again, such as 1:30-2:10")
    rv.add_argument("--styles", help="comma-separated sound words for the new passage or take, no artist names")
    rv.add_argument("--text", default="", help="section text for a redo, such as '[Drop] {bigger, brighter lead}'")
    rv.add_argument("--strength", choices=("low", "medium", "high", "xhigh"), default="medium",
                    help="how closely a new take follows the track")
    rv.add_argument("--stems", action="store_true", help="split the track into stems")
    rv.add_argument("--references", type=Path, nargs="*", help="packages whose master the result is matched to")
    rv.add_argument("-o", "--output", type=Path)
    rv.add_argument("--send", action="store_true", help="really send (costs money); default is a dry run")
    rv.set_defaults(run=cmd_revise)
    le = sub.add_parser("learn", help="learn every track of a playlist (YouTube, SoundCloud, Spotify or a text file)")
    le.add_argument("source", help="'Artist - Title', a track or playlist link, or a text file with one per line")
    le.add_argument("--limit", type=int, default=20)
    le.set_defaults(run=cmd_learn)
    pl = sub.add_parser("play", help="play every generated track as one playlist, best first")
    pl.add_argument("folder", type=Path, nargs="?", default=Path("out") / "generate")
    pl.add_argument("--list", action="store_true", help="only list the playlist")
    pl.set_defaults(run=cmd_play)

    rs = sub.add_parser("replay", help="rebuild the track from numbers alone and score how close it sounds (needs demucs)")
    rs.add_argument("out", type=Path)
    rs.add_argument("--mp3", action="store_true")
    rs.set_defaults(run=cmd_replay)

    rx = sub.add_parser("remix", help="change a track's tempo, key, kick or layers and play it again from its numbers (needs demucs)")
    rx.add_argument("out", type=Path)
    rx.add_argument("--tempo", type=float, help="BPM (default: the track's own, made even)")
    rx.add_argument("--key", help='semitones up or down, such as -3, or a key such as "A minor"')
    rx.add_argument("--kick", help="four, broken, half, or your own 16ths from the downbeat, such as x...x..x..x.x...")
    rx.add_argument("--drums", type=Path, help="play the drums of this other package instead")
    rx.add_argument("--without", nargs="+", default=[], choices=("drums", "bass", "voice", "melody"), help="layers to leave out")
    rx.add_argument("-o", "--output", type=Path, help="the file to write (default <out>/remix.wav)")
    rx.add_argument("--mp3", action="store_true")
    rx.set_defaults(run=cmd_remix)

    ex = sub.add_parser("export", help="open it in a music program: MIDI lined up with the audio, stems, and labels")
    ex.add_argument("out", type=Path)
    ex.add_argument("-o", "--output", type=Path, help="project folder (default <out>/project)")
    ex.add_argument("--stems", action="store_true", help="separate the parts first (demucs) when the package has no stems")
    ex.set_defaults(run=cmd_export)

    e = sub.add_parser("eval", help="score the analysis on synthesized tracks with known answers")
    e.add_argument("--count", type=int, help="tracks to score (30; 18 with --notes; all with --dataset)")
    e.add_argument("--seed", type=int, help="which tracks to synthesize (2026; 900 with --notes)")
    e.add_argument("--notes", action="store_true", help="score drum hits and bass notes instead (needs demucs)")
    e.add_argument("--dataset", type=Path, help="score your own labelled recordings: audio with .bpm, .key or .beats files of the same name")
    e.add_argument("--jobs", type=int, default=4, help="tracks scored at once (4; at most 3 with --notes)")
    e.add_argument("--write", type=Path, help="write the results Markdown here (e.g. eval/RESULTS.md)")
    e.set_defaults(run=cmd_eval)

    c = sub.add_parser("check", help="validate an AUDIO.md package")
    c.add_argument("out", type=Path)
    c.set_defaults(run=cmd_check)
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # a Windows pipe may not know every letter we print
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parser().parse_args(argv)
    try:
        args.run(args)
    except (AnalysisError, OSError) as exc:
        print(f"rea-audio: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

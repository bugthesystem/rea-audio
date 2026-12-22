"""Generate with a music engine from our plan: the breakdown becomes the engine's composition plan.

rea-audio measures and plans (form, energy curve, chords, key, tempo, sound) and masters the result to
the references; an engine (ElevenLabs Music, or ACE-Step run locally) makes the audio. Styles describe
sound only: no artist or song names go to an engine. Nothing is sent without `send=True`, and the
dry run shows the request and its estimated cost first."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from .genres import GENRES, ROLES as GENRE_ROLES
from .media import AnalysisError


ELEVENLABS_URL = "https://api.elevenlabs.io/v1/music"
PRICE_PER_MINUTE = 0.60  # USD, fal's listed rate for ElevenLabs Music; on an ElevenLabs plan it is credits
MAX_CHUNK, MIN_CHUNK, MAX_CHUNKS, MAX_TOTAL = 120.0, 3.0, 30, 600.0

GLOBAL_STYLES = {
    "techno": ["driving techno", "four-on-the-floor kick", "rolling sixteenth bassline", "hypnotic",
               "dark atmosphere", "analog synthesizers", "club mix"],
    # High-tech minimal, described by sound (engines refuse artist names).
    "hightech": ["high-tech minimal", "tight punchy kick", "bouncy offbeat bassline", "quirky detuned synth plucks",
                 "glitchy percussion", "dark playful melody", "crisp shuffled hi-hats"],
    "melodic": ["melodic techno", "emotional", "lush evolving pads", "arpeggiated synths", "four-on-the-floor kick",
                "deep rolling bass", "wide stereo"],
}
VOICES = ["vocals", "lyrics", "singing", "rap"]
INSTRUMENTAL = VOICES + ["acoustic guitar", "lo-fi"]
ROLES = {
    "intro": ("Intro", ["sparse", "kick and hats only", "filtered synths"], "elements enter one by one"),
    "build": ("Build", ["rising tension", "filter opening", "snare roll", "riser"], "tension rises into the drop"),
    "drop": ("Drop", ["full energy", "heavy kick", "driving bass", "lead hook"], "the full groove hits hard"),
    "groove": ("Groove", ["steady groove", "percussion variations", "subtle synth movement"], "the groove rolls on"),
    "breakdown": ("Breakdown", ["no kick", "atmospheric pads", "emotional chords", "choir"], "the drums drop out"),
    "outro": ("Outro", ["stripped back", "elements fade out", "DJ-friendly ending"], "layers leave one by one"),
}


def _roles(sections):
    """Intro, build, drop, groove, breakdown or outro for each section, from the energy curve."""
    energy = [float(s.get("energy", 0.5)) for s in sections]
    lo, hi = min(energy), max(energy)
    quiet = lo + 0.35 * (hi - lo)  # relative to this track's own range: a flat curve still has its low points
    roles = []
    for i, e in enumerate(energy):
        nxt = energy[i + 1] if i + 1 < len(energy) else None
        prev = energy[i - 1] if i else None
        if i == 0:
            roles.append("intro")
        elif i == len(energy) - 1:
            roles.append("outro")
        elif e <= quiet:
            roles.append("breakdown")
        elif nxt is not None and nxt > e + 0.12:
            roles.append("build")
        elif prev is not None and e > prev + 0.12:
            roles.append("drop")
        else:
            roles.append("drop" if e >= max(energy) - 0.05 else "groove")
    return roles


SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
FLAT_KEYS = {("major", k) for k in (5, 10, 3, 8, 1, 6)} | {("minor", k) for k in (2, 7, 0, 5, 10, 3)}


def chord_name(chord, key, mode):
    """A chord spelled the way the key is written (F minor writes Db and Bbm, not C# and A#m)."""
    root, quality = chord
    names = FLATS if (mode, key) in FLAT_KEYS else SHARPS
    return names[root % 12] + ("m" if quality == "min" else "")


DIATONIC = {"minor": {0: "min", 2: "min", 3: "maj", 5: "min", 7: "min", 8: "maj", 10: "maj"},
            "major": {0: "maj", 2: "min", 4: "min", 5: "maj", 7: "maj", 9: "min", 11: "min"}}


def in_key(chord, key, mode):
    """The chord as the key's own triad, or None when its root is outside the key: detection noise
    (a semitone flip, a stray borrowed chord) would only confuse an engine. A major V stays major."""
    root, quality = chord
    degree = (root - key) % 12
    if degree not in DIATONIC[mode]:
        return None
    if degree == 7 and quality == "maj":
        return chord
    return (root, DIATONIC[mode][degree])


def describe(realized, style):
    """The track as engine-neutral sections: name, role, seconds, energy, chord changes."""
    beat = 60.0 / realized["tempo"]
    meter = realized.get("meter", 4)
    roles = [s.get("role") for s in realized["sections"]] if style in GENRES else _roles(realized["sections"])
    out = []
    for s, role in zip(realized["sections"], roles):
        if out and out[-1]["role"] == role and role not in ("intro", "outro"):
            # Neighbouring sections with one role are one passage to an engine: merge, keep its first chords.
            prev = out[-1]
            prev["seconds"] += len(s["chords"]) * meter * beat
            prev["energy"] = round(max(prev["energy"], float(s.get("energy", 0.5))), 2)
            continue
        changes = []
        for c in s["chords"]:
            c = in_key(c, realized["key"], realized["mode"]) if c else None
            if c and (not changes or changes[-1] != c):
                changes.append(c)
        out.append({"label": s["label"], "role": role, "seconds": len(s["chords"]) * meter * beat,
                    "energy": round(float(s.get("energy", 0.5)), 2),
                    "chords": " ".join(chord_name(c, realized["key"], realized["mode"]) for c in changes[:8])})
    return out


def _chunks(sections):
    """Sections fitted to the engine's limits: 3-120 s a chunk, at most 30, at most 10 minutes."""
    total = sum(s["seconds"] for s in sections)
    if total > MAX_TOTAL:
        raise AnalysisError(f"the plan runs {total / 60:.1f} min; engines take at most {MAX_TOTAL / 60:.0f} min")
    chunks = []
    for s in sections:
        pieces = max(1, int(-(-s["seconds"] // MAX_CHUNK)))
        for k in range(pieces):
            chunks.append({**s, "seconds": s["seconds"] / pieces, "part": (k + 1, pieces)})
    while len(chunks) > MAX_CHUNKS or any(c["seconds"] < MIN_CHUNK for c in chunks):
        i = min(range(len(chunks) - 1), key=lambda j: chunks[j]["seconds"] + chunks[j + 1]["seconds"])
        a, b = chunks[i], chunks.pop(i + 1)
        chunks[i] = {**a, "seconds": a["seconds"] + b["seconds"]}
    return chunks


def elevenlabs_body(sections, realized, style, seed=None):
    """The POST /v1/music body: a music_v2_5 composition plan, one chunk per section (or part of one)."""
    from .vary import key_name
    key = key_name(realized["key"], realized["mode"])
    mode = realized["mode"]
    genre = GENRES.get(style)
    sound = genre["sound"] if genre else GLOBAL_STYLES.get(style, GLOBAL_STYLES["techno"])
    keep = sound[:3] if genre else []  # a genre is named in every chunk, or later sections drift to a generic one
    first = sound + [f"{realized['tempo']:.0f} BPM", key, f"{mode} key",
                                                                 "instrumental"]
    # Engines drift to the major (3 of 4 early tracks did): name the mode in every chunk, refuse the other.
    other = "major key" if mode == "minor" else "minor key"
    chunks = []
    for i, c in enumerate(_chunks(sections)):
        name, styles, direction = (GENRE_ROLES if genre else ROLES)[c["role"]]
        text = f"[{name}]\n{{{direction}}}"
        if c["chords"]:
            text += f"\n{{chords: {c['chords']}}}"
        chunks.append({"text": text, "duration_ms": int(round(c["seconds"] * 1000)),
                       "positive_styles": (first if i == 0 else keep + [key]) + styles + [f"energy {c['energy']:.1f} of 1"],
                       "negative_styles": (VOICES + genre.get("avoid", []) if genre else INSTRUMENTAL) + [other]})
    body = {"model_id": "music_v2_5", "composition_plan": {"chunks": chunks}}
    if seed is not None:
        body["seed"] = int(seed)
    return body


def acestep_input(sections, realized, style):
    """ACE-Step's inputs: comma-separated tags, a structure-only lyric sheet, and the length in seconds."""
    from .vary import key_name
    genre = GENRES.get(style)
    roles = GENRE_ROLES if genre else ROLES
    tags = (genre["sound"] if genre else GLOBAL_STYLES.get(style, GLOBAL_STYLES["techno"])) + [f"{realized['tempo']:.0f} bpm",
                                                               key_name(realized["key"], realized["mode"]), "instrumental"]
    sheet = "\n\n".join(f"[{roles[s['role']][0].lower()}]\n[instrumental]" for s in sections)
    return {"tags": ", ".join(tags), "lyrics": sheet, "audio_duration": round(sum(s["seconds"] for s in sections), 1)}


def load_env(path=".env"):
    """Keys from a local .env (KEY=value lines) into the environment, without overriding what is set.
    Values are never printed or logged."""
    env = Path(path)
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name and not name.startswith("#") and value.strip():
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def cost(sections):
    minutes = sum(s["seconds"] for s in sections) / 60
    return {"minutes": round(minutes, 2), "usd_estimate": round(-(-minutes // 1) * PRICE_PER_MINUTE, 2)}


def send_elevenlabs(body, out_path, api_key=None, output_format="mp3_44100_192"):
    """POST the plan to ElevenLabs; writes the audio and returns the response headers (they carry the song id)."""
    api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        raise AnalysisError("set ELEVENLABS_API_KEY in the environment to send to ElevenLabs")
    request = urllib.request.Request(f"{ELEVENLABS_URL}?output_format={output_format}", data=json.dumps(body).encode(),
                                     headers={"xi-api-key": api_key, "Content-Type": "application/json"}, method="POST")
    for attempt in range(5):  # rate limits (429) are retried with a growing wait
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                Path(out_path).write_bytes(response.read())
                return dict(response.headers)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 4:
                raise
            time.sleep(15 * 2 ** attempt)


# Listening -------------------------------------------------------------------

def listen(wav, realized, sections, goal, out_dir, log=print):
    """rea-audio listens to what the engine made: analyses it and scores how well it kept the plan
    (key, tempo, the energy curve over time) and how close its mix sits to the references."""
    from . import master, media, pipeline, synth
    breakdown = pipeline.decompose(wav, out_dir, images=False, log=lambda *a: None)
    music = breakdown.get("music") or {}
    key = music.get("key") or {}
    from .vary import key_name, parse_key
    planned_key = (realized["key"], realized["mode"])
    heard_key = parse_key(f"{key.get('tonic')} {key.get('mode')}") if key.get("tonic") else None
    key_score = 1.0 if heard_key == planned_key else 0.5 if heard_key and heard_key[0] == (planned_key[0] + (3 if planned_key[1] == "minor" else -3)) % 12 else 0.0
    bpm = (music.get("tempo") or {}).get("bpm") or 0
    ratio = min((abs(bpm * m / realized["tempo"] - 1) for m in (0.5, 1, 2)), default=1) if bpm else 1
    tempo_score = float(max(0.0, 1 - ratio / 0.04))
    # Energy over time, one value a second: the plan's sections against what was heard.
    total = int(sum(s["seconds"] for s in sections))
    planned = np.concatenate([[s["energy"]] * int(round(s["seconds"])) for s in sections])[:total]
    heard = np.zeros(len(planned))
    for sec in music.get("sections") or []:
        heard[int(sec["start"]):int(sec["end"])] = float(sec.get("energy", 0.5))
    n = min(len(planned), len(heard))
    curve = float(np.corrcoef(planned[:n], heard[:n])[0, 1]) if n > 10 and planned[:n].std() and heard[:n].std() else 0.0
    parts = {"key": key_score, "tempo": tempo_score, "energy curve": max(0.0, curve)}
    mix_gap = None
    if goal.get("spectrum"):  # a genre made without references has no mix to be compared with
        audio = media.decode(wav, synth.SR, 1)[0]
        mix_gap = round(float(np.abs(master.spectrum(audio) - np.asarray(goal["spectrum"])).mean()), 2)
        parts["mix"] = float(max(0.0, 1 - mix_gap / 6))
    result = {"score": round(100 * float(np.mean(list(parts.values()))), 1),
              "parts": {k: round(100 * v, 1) for k, v in parts.items()},
              "heard": {"key": key_name(*heard_key) if heard_key else None, "bpm": bpm,
                        "sections": len(music.get("sections") or []), "mix_gap_db": mix_gap},
              "planned": {"key": key_name(*planned_key), "bpm": realized["tempo"]}}
    return result

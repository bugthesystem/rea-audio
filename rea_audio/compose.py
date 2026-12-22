"""Turn a plan (tempo, key, form, chords, energy) into a new arrangement and render it.

A plan carries only structure: the melody, voicings, bass lines and drum parts
are written here from a seed, never copied from the source audio.
"""

import numpy as np

from . import synth

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}

# Drum grids: 16 steps per 4/4 bar; values are velocities.
GRIDS = {
    "four": {"kick": {0: 1, 4: 1, 8: 1, 12: 1}, "clap": {4: .9, 12: .9},
             "open_hat": {2: .6, 6: .6, 10: .6, 14: .6}, "hat": {1: .3, 3: .35, 5: .3, 7: .35, 9: .3, 11: .35, 13: .3, 15: .35}},
    "boombap": {"kick": {0: 1, 7: .7, 10: .9}, "snare": {4: .9, 12: .95},
                "hat": {0: .5, 2: .35, 4: .5, 6: .35, 8: .5, 10: .35, 12: .5, 14: .4}},
    "backbeat": {"kick": {0: 1, 8: .95, 10: .6}, "snare": {4: 1, 12: 1},
                 "hat": {0: .5, 2: .4, 4: .5, 6: .4, 8: .5, 10: .4, 12: .5, 14: .4}},
    "trap": {"kick": {0: 1, 6: .8, 11: .85}, "snare": {8: 1},
             "hat": {i: (.45 if i % 2 == 0 else .3) for i in range(16)}},
    "soft": {"kick": {0: .7, 8: .5}, "hat": {4: .25, 12: .25}},
    "techno": {"kick": {0: 1, 4: 1, 8: 1, 12: 1}, "clap": {4: .5, 12: .55},
               "hat": {2: .55, 6: .55, 10: .55, 14: .55, 1: .15, 3: .2, 5: .15, 7: .2, 9: .15, 11: .2, 13: .15, 15: .2},
               "open_hat": {6: .3, 14: .35}},
}

STYLES = {
    "lofi": dict(tempo=(68, 90), swing=0.58, grid="boombap", chords="keys", seventh=True, bass="bass",
                 bass_line="walk", melody="bell", arp=None, reverb=0.28, lowpass=5200, crackle=True,
                 about="dusty electric piano with sevenths, swung boom-bap drums, soft bass, bell melody"),
    "house": dict(tempo=(118, 126), swing=0.5, grid="four", chords="pad", seventh=True, bass="bass",
                  bass_line="offbeat", melody="pluck", arp="pluck", reverb=0.22, lowpass=None, sidechain=0.6,
                  about="four-on-the-floor, offbeat bass, side-chained pad, plucked arpeggio"),
    "synthwave": dict(tempo=(92, 118), swing=0.5, grid="backbeat", chords="pad", seventh=False, bass="bass",
                      bass_line="eighths", melody="lead", arp="pluck", reverb=0.38, lowpass=None,
                      about="driving eighth-note bass, big backbeat, wide pad, square lead"),
    "ambient": dict(tempo=(56, 84), swing=0.5, grid="soft", chords="pad", seventh=True, bass="bass",
                    bass_line="long", melody="bell", arp=None, reverb=0.6, lowpass=7000, drums_from=0.75,
                    about="long pads, sparse bells, almost no drums, large space"),
    "techno": dict(tempo=(130, 138), swing=0.53, grid="techno", chords="stab", seventh=False, bass="bass",
                   bass_line="rolling", melody="pluck", arp="pluck", reverb=0.3, lowpass=11000, sidechain=0.55, width=0.5,
                   bass_bright=0.3, melody_from=2.0, arp_from=0.8, kick_drive=4.0, rumble=0.55,
                   acid=True, breakdowns=True, vamp=4, hook="pluck", impact=True,
                   choir=True, bell_intro=True, poly_hook=True, answer=True, journey=True,
                   about="driving techno: distorted kick with a low rumble, rolling sixteenth bass, offbeat dub stabs"),
    "melodic": dict(tempo=(118, 126), swing=0.5, grid="techno", chords="pad", seventh=True, bass="bass",
                    bass_line="rolling", melody="lead", arp="pluck", reverb=0.55, lowpass=None, sidechain=0.45,
                    bass_bright=0.45, breakdowns=True, impact=True, choir=True, bell_intro=True, kick_drive=2.5, journey=True,
                    about="melodic techno: steady four-on-the-floor, rolling bass, wide seventh-chord pads, lead and arpeggio"),
    "trap": dict(tempo=(130, 150), swing=0.5, grid="trap", chords="pad", seventh=False, bass="sub808",
                 bass_line="808", melody="bell", arp=None, reverb=0.25, lowpass=None, rolls=True,
                 about="half-time snare, rolling hats, gliding 808, dark pad and bell"),
}

PARTS = {  # gain, pan, reverb send
    "kick": (0.9, 0.0, 0.03), "snare": (0.6, 0.05, 0.2), "clap": (0.75, -0.05, 0.2),
    "hat": (0.6, 0.3, 0.08), "open_hat": (0.45, -0.25, 0.1), "bass": (0.5, 0.0, 0.0),
    "sub808": (0.75, 0.0, 0.0), "pad": (0.28, 0.0, 0.5), "keys": (0.35, -0.1, 0.35),
    "pluck": (0.3, 0.35, 0.4), "lead": (0.26, -0.2, 0.35), "bell": (0.3, 0.25, 0.55),
    "stab": (0.28, 0.0, 0.6), "acid": (0.27, 0.12, 0.18), "riser": (0.2, 0.0, 0.5), "crash": (0.35, -0.1, 0.4), "choir": (0.3, 0.0, 0.6),
    "boom": (0.75, 0.0, 0.12),
}


def chord_name(root, quality):
    return PITCHES[root % 12] + ("m" if quality == "min" else "")


def parse_chord(name):
    if not name or name in ("N", "-"):
        return None
    minor = name.endswith("m")
    root = name[:-1] if minor else name
    if root not in PITCHES:
        raise ValueError(f"unknown chord {name}")
    return PITCHES.index(root), "min" if minor else "maj"


def diatonic(key, mode):
    """Triads on each degree: (root pitch class, quality)."""
    scale = SCALES[mode]
    triads = []
    for d in range(7):
        third = (scale[(d + 2) % 7] - scale[d]) % 12
        triads.append(((key + scale[d]) % 12, "maj" if third == 4 else "min"))
    return triads


def degree_of(root, key, mode):
    offset = (root - key) % 12
    scale = SCALES[mode]
    return scale.index(offset) if offset in scale else None


def reharmonize(chords, key, mode, rng, rate=0.35):
    """Swap chords for diatonic neighbours a third away (I<->vi, IV<->ii, ...)."""
    triads = diatonic(key, mode)
    out = []
    for chord in chords:
        d = degree_of(chord[0], key, mode) if chord else None
        if d is not None and d != 0 and rng.random() < rate:
            chord = triads[(d + rng.choice([-2, 2])) % 7]
        out.append(chord)
    return out


def remap_mode(chords, key, mode, new_key, new_mode):
    """Carry a progression by scale degree into another key and mode."""
    old, new = diatonic(key, mode), diatonic(new_key, new_mode)
    out = []
    for chord in chords:
        if chord is None:
            out.append(None)
            continue
        d = degree_of(chord[0], key, mode)
        if d is not None and old[d][1] == chord[1]:
            out.append(new[d])
        else:
            out.append(((chord[0] - key + new_key) % 12, chord[1]))
    return out


def chord_tones(chord, key, mode, seventh):
    root, quality = chord
    tones = [0, 3 if quality == "min" else 4, 7]
    if seventh:
        dominant = quality == "maj" and (root - key) % 12 == 7
        tones.append(10 if quality == "min" or dominant else 11)
    return [(root + t) % 12 for t in tones]


def voice(pcs, previous, low=55, high=74):
    """Closest voicing to the previous chord, inside [low, high]."""
    options = []
    for inversion in range(len(pcs)):
        order = pcs[inversion:] + pcs[:inversion]
        stacked = [order[0]]
        for pc in order[1:]:
            stacked.append(stacked[-1] + ((pc - stacked[-1]) % 12 or 12))
        for octave in range(11):
            notes = [n + 12 * octave for n in stacked]
            if min(notes) >= low and max(notes) <= high:
                options.append(notes)
    if not options:
        return [60 + (pc - 60) % 12 for pc in pcs]
    if previous is None:
        return min(options, key=lambda n: abs(np.mean(n) - 64))
    return min(options, key=lambda n: sum(min(abs(a - b) for b in previous) for a in n))


def fit_tempo(source, low, high):
    for candidate in (source, source * 2, source / 2):
        if low <= candidate <= high:
            return round(candidate, 1)
    return float(min(max(source, low), high))


def _melody(section, bars_chords, key, mode, seed, meter, energy):
    """A motif per section label, realized against each bar's chord."""
    rng = np.random.default_rng([seed, sum(map(ord, section["label"]))])
    scale = [(key + s) % 12 for s in SCALES[mode]]
    density = 0.35 + 0.5 * energy
    steps = meter * 2
    rhythm = [i for i in range(steps * 2) if (i % 4 == 0) or rng.random() < density * (0.7 if i % 2 else 1)]
    contour = rng.choice([-2, -1, -1, 1, 1, 2, 0, 3, -3], size=len(rhythm))
    notes = []
    pitch = 67 + (key % 12) - (12 if key % 12 > 5 else 0)
    for bar_pair in range(0, len(bars_chords), 2):
        answer = (bar_pair // 2) % 2 == 1
        for idx, step in enumerate(rhythm):
            bar = bar_pair + step // steps
            if bar >= len(bars_chords):
                break
            chord = bars_chords[bar]
            if answer and idx >= len(rhythm) - 3:
                move = -abs(int(contour[idx])) or -1
            else:
                move = int(contour[idx])
            target = pitch + move * 2
            strong = step % (steps // 2) == 0
            allowed = chord_tones(chord, key, mode, False) if (chord and strong) else scale
            candidates = [n for n in range(58, 84) if n % 12 in allowed]
            pitch = min(candidates, key=lambda n: (abs(n - target), n))
            nxt = rhythm[idx + 1] if idx + 1 < len(rhythm) else steps * 2
            length = (nxt - step) * 0.5
            notes.append(dict(start=bar_pair * meter + step * 0.5, length=max(0.4, length * 0.9),
                              note=pitch, velocity=0.65 + 0.25 * (1 if strong else 0)))
    return notes


# Techno harmony: few chords, held long, all close to home (degree in semitones above the tonic, quality).
VAMP_PALETTE = {"minor": [(0, "min"), (8, "maj"), (10, "maj"), (5, "min"), (3, "maj")],
                "major": [(0, "maj"), (5, "maj"), (7, "maj"), (9, "min")]}


# Moving harmony in the language of melodic techno (Kr4nus "I Might Love You": A↔Am, E, then
# F–G–C–Am): the same root flipping major and minor, a major V, and the ♭VI–♭VII–♭III–i run.
JOURNEY = {"minor": [[(0, "min"), (0, "maj"), (0, "min"), (7, "maj")],
                     [(8, "maj"), (10, "maj"), (3, "maj"), (0, "min")],
                     [(0, "min"), (8, "maj"), (10, "maj"), (7, "maj")],
                     [(5, "min"), (8, "maj"), (7, "maj"), (0, "min")]],
           "major": [[(0, "maj"), (0, "min"), (0, "maj"), (7, "maj")],
                     [(5, "maj"), (7, "maj"), (9, "min"), (0, "maj")],
                     [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")],
                     [(2, "min"), (5, "maj"), (7, "maj"), (0, "maj")]]}
TURNS = {"minor": [(7, "maj"), (10, "maj"), (5, "min")], "major": [(7, "maj"), (5, "maj"), (2, "min")]}


def _journey(n_bars, key, mode, label, visit, energy, seed):
    """Each section label owns a progression; louder sections change chord every two bars, quiet ones
    every four. A return keeps its progression but turns the last chord differently each visit."""
    rng = np.random.default_rng([seed, sum(map(ord, label))])
    cycle = list(JOURNEY[mode][rng.integers(len(JOURNEY[mode]))])
    if visit:
        cycle[-1] = TURNS[mode][(visit - 1) % len(TURNS[mode])]
    hold = 2 if energy >= 0.6 else 4
    return [((key + cycle[(b // hold) % 4][0]) % 12, cycle[(b // hold) % 4][1]) for b in range(n_bars)]


def _vamp(chords, key, mode, bars):
    """Hold one chord per `bars` bars, snapped to the palette; a section starts at home."""
    palette = VAMP_PALETTE[mode]
    out = []
    for start in range(0, len(chords), bars):
        source = next((c for c in chords[start:start + bars] if c), None)
        if start == 0 or source is None:
            degree, quality = palette[0]
        else:
            rel = (source[0] - key) % 12
            degree, quality = min(palette, key=lambda p: (min((p[0] - rel) % 12, (rel - p[0]) % 12), p[1] != source[1]))
        out += [((key + degree) % 12, quality)] * min(bars, len(chords) - start)
    return out


def _dub(chord):
    """The dub-techno stab: a triad with the octave on top, moved in parallel, kept low. Richer shapes
    blur the key: a minor 7th holds the relative major, an add-9 leans to the minor fifth."""
    root, quality = chord
    base = 48 + (root - 48) % 12
    return [base + t for t in ((0, 3, 7, 12) if quality == "min" else (0, 4, 7, 12))]


def _in_scale(note, key, mode):
    scale = {(key + d) % 12 for d in SCALES[mode]}
    return min((note + d for d in (0, -1, 1, -2, 2)), key=lambda n: (n % 12 not in scale, abs(n - note)))


# A darker, cinematic turn for breakdowns (degree in semitones above the tonic, quality).
CINEMATIC = {"minor": [(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")],
             "major": [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")]}

HOOK_INTERVALS = {"minor": (0, 0, 0, 1, 3, 7, 10, 12), "major": (0, 0, 0, 2, 4, 7, 9, 12)}


def _hook(mode, rng):
    """One riff for the whole track: four to six notes on a bar of 16ths, mostly off the beat,
    from the tonic and a few intervals near it (the minor second gives the phrygian bite)."""
    count = int(rng.integers(4, 7))
    offbeat = [k for k in range(16) if k % 4]
    steps = sorted({0} | set(int(x) for x in rng.choice(offbeat, size=count - 1, replace=False)))
    intervals = [0] + [int(rng.choice(HOOK_INTERVALS[mode])) for _ in steps[1:]]
    return list(zip(steps, intervals))


def _mutate(hook, rng):
    """One small change, so a repeat is the same riff, a little moved: shift a note by a 16th,
    change one interval, or lift the last note an octave."""
    hook = list(hook)
    i = int(rng.integers(1, len(hook)))
    move = rng.random()
    if move < 0.4:
        taken = {s for s, _ in hook}
        step = hook[i][0] + int(rng.choice([-1, 1]))
        if 0 < step < 16 and step not in taken:
            hook[i] = (step, hook[i][1])
    elif move < 0.8:
        hook[i] = (hook[i][0], int(rng.choice(HOOK_INTERVALS["minor" if 3 in [iv for _, iv in hook] else "major"])))
    else:
        hook[-1] = (hook[-1][0], hook[-1][1] + 12 if hook[-1][1] < 12 else hook[-1][1] - 12)
    return sorted(hook)


ARP_SHAPES = ("up", "down", "updown", "poly3", "walk")


def _arp(voicing, shape, rng, steps):
    """Arpeggio pitches for one bar of 16ths. poly3 cycles three notes against the four-step beat."""
    tones = sorted(voicing) + [sorted(voicing)[0] + 12]
    if shape == "down":
        seq = tones[::-1]
    elif shape == "updown":
        seq = tones + tones[-2:0:-1]
    elif shape == "poly3":
        seq = [tones[0], tones[2], tones[-1]]
    elif shape == "walk":
        seq, i = [], 0
        for _ in range(steps):
            i = int(np.clip(i + rng.choice([-1, 1, 1, 2]), 0, len(tones) - 1))
            seq.append(tones[i])
    else:
        seq = tones
    return [seq[k % len(seq)] for k in range(steps)]


def _acid_pattern(root, mode, rng):
    """16 steps of (semitones above root or None, accent); built from root, octave, minor third, fifth, flat seventh."""
    third = 3 if mode == "minor" else 4
    pool = [0, 0, 0, 12, third, 7, 10, 12]
    return [(int(rng.choice(pool)) if rng.random() < 0.72 else None, bool(rng.random() < 0.28)) for _ in range(16)]


def _signature(seed, style):
    """A track's own sound, drawn from its seed: kick tuning, decay, drive and click, hat brightness and
    length, bass tone, and which voice carries the hook. Two seeds give two different-sounding tracks."""
    rng = np.random.default_rng([seed, 1979])
    voices = [v for v in ("pluck", "lead", "bell", "keys") if v in synth.VOICES]
    return {"kick": {"tune": round(rng.uniform(43, 56), 1), "decay": round(rng.uniform(3.8, 7.0), 1),
                     "drive": round((style.get("kick_drive") or 1.0) * rng.uniform(0.55, 1.45), 2),
                     "click": round(rng.uniform(0.15, 0.55), 2)},
            "hat": {"low": round(rng.uniform(5200, 8800), -2), "decay": round(rng.uniform(28, 70))},
            "bass": {"bright": round(rng.uniform(0.18, 0.65), 2)},
            "hook": style.get("hook") and str(rng.choice(voices)),
            # The mix: how bright, how much room, how much rumble, and which parts lead.
            "lowpass": round(rng.uniform(11000, 18000), -2), "reverb": round(style["reverb"] * rng.uniform(0.5, 1.8), 2),
            "rumble": round((style.get("rumble") or 0) * rng.uniform(0.3, 1.6), 2),
            "gain": {part: round(float(rng.uniform(0.5, 1.7)), 2)
                     for part in ("stab", "pad", "pluck", "lead", "bell", "keys", "acid", "choir", "hat", "bass")}}


def _chapter(sig, chapter, seed):
    """After each breakdown the track comes back changed: the kick retuned, hats and bass recoloured."""
    if not chapter:
        return sig
    rng = np.random.default_rng([seed, 77, chapter])
    kick = dict(sig["kick"], tune=round(sig["kick"]["tune"] + rng.choice([-3, -2, 2, 3]), 1),
                drive=round(sig["kick"]["drive"] * rng.uniform(0.8, 1.3), 2))
    hat = sig["hat"] if "eq" in sig["hat"] else \
        dict(sig["hat"], low=round(min(9500, max(4500, sig["hat"]["low"] + rng.uniform(-1500, 1500))), -2))
    bass = {"bright": round(min(0.8, max(0.12, sig["bass"]["bright"] + rng.uniform(-0.2, 0.2))), 2)}
    return {**sig, "kick": kick, "hat": hat, "bass": bass}


def arrange(plan, style_name, seed=0, develop=True):
    """Return a list of note dicts (part, note, start, length in beats, velocity, optional params).

    Beyond the bar-by-bar parts, the arrangement develops: 8-bar phrases end in fills or kick drops,
    16-bar blocks change the hat pattern and arpeggio shape, the filter on stabs, arps and acid opens
    across each section, louder sections are announced by a riser and a crash, quiet ones become
    breakdowns, and layers enter one by one at the start. develop=False gives the plain bar-by-bar
    arrangement, which the eval uses so its answer key stays exact and its numbers stay comparable."""
    style = STYLES[style_name]
    key, mode, meter = plan["key"], plan["mode"], plan.get("meter", 4)
    rng = np.random.default_rng(seed)
    notes = []
    previous_voicing = None
    bar_index = 0
    grid = dict(GRIDS[style["grid"]])
    if plan.get("hats") and "hat" in grid:
        # Hat feel measured from the sources: their off-beat 16ths, our on-beat hats.
        grid["hat"] = {**{k: v for k, v in grid["hat"].items() if k % 4 == 0}, **{int(k): v for k, v in plan["hats"].items()}}
    step_beats = meter / 16
    swing = (style["swing"] - 0.5) * 0.5
    sections = plan["sections"]
    acid_rng = np.random.default_rng([seed, 303])
    hook_rng = np.random.default_rng([seed, 7])
    theme = _hook(mode, hook_rng) if (style.get("hook") or style.get("bell_intro")) else None
    # A breakdown is a middle section clearly quieter than the track's usual level.
    quiet = min(0.6, float(np.median([float(x.get("energy", 0.5)) for x in sections])) - 0.15)
    acid_patterns = {}
    impact = develop and style.get("impact")
    peak = max(float(x.get("energy", 0.5)) for x in sections)
    climax = max(i for i, x in enumerate(sections) if float(x.get("energy", 0.5)) >= peak - 0.05)
    signature = _signature(seed, style) if develop and style.get("journey") else None
    if signature and plan.get("kit"):  # drums fitted to the references replace the seed-drawn ones
        signature.update({part: plan["kit"][part] for part in ("kick", "clap", "hat") if part in plan["kit"]})
    hook_voice = (signature or {}).get("hook") or style.get("hook")
    chapters, chapter = [], 0
    for si, section in enumerate(sections):
        energy = float(section.get("energy", 0.5))
        if style.get("journey") and develop:
            visit = sum(1 for prev in sections[:si] if prev["label"] == section["label"])
            chords = _journey(len(section["chords"]), key, mode, section["label"], visit, energy, seed)
        elif style.get("vamp"):
            chords = _vamp(section["chords"], key, mode, style["vamp"])
        else:
            chords = section["chords"]
        n_bars = len(chords)
        if develop and style.get("choir") and energy <= quiet and 0 < si < len(sections) - 1:
            # The breakdown turns cinematic: a darker progression, two bars a chord, sung by the choir.
            cycle = CINEMATIC[mode]
            chords = [((key + cycle[(b // 2) % len(cycle)][0]) % 12, cycle[(b // 2) % len(cycle)][1]) for b in range(n_bars)]
        section_start = len(notes)
        nxt = sections[si + 1] if si + 1 < len(sections) else None
        build = develop and bool(nxt) and float(nxt.get("energy", 0.5)) > energy + 0.12 and n_bars >= 4
        breakdown = develop and style.get("breakdowns") and energy <= quiet and 0 < si < len(sections) - 1
        prev_energy = float(sections[si - 1].get("energy", 0.5)) if si else 0.0
        if develop and si and prev_energy + 0.12 < energy:
            notes.append(dict(part="crash", note=0, start=bar_index * meter, length=1.0, velocity=0.8))
            if impact:  # the drop lands with a boom
                notes.append(dict(part="boom", note=0, start=bar_index * meter, length=1.0, velocity=0.9))
        if build and impact:  # one beat of silence before the drop
            notes.append(dict(part="gap", note=0, start=(bar_index + n_bars) * meter - 1, length=1.0, velocity=1.0))
        if build:
            riser_bars = min(4, n_bars)
            notes.append(dict(part="riser", note=60, start=(bar_index + n_bars - riser_bars) * meter,
                              length=riser_bars * meter, velocity=0.55 + 0.3 * energy))
            notes.append(dict(part="sweep", note=0, start=(bar_index + n_bars - riser_bars) * meter,
                              length=riser_bars * meter, velocity=1.0))
        chapters.append((bar_index * meter, chapter))
        chapter += bool(breakdown)
        drums_on = energy >= style.get("drums_from", 0.28) and not breakdown
        if style.get("acid") and section["label"] not in acid_patterns:
            acid_patterns[section["label"]] = _acid_pattern(0, mode, acid_rng)
        acid = list(acid_patterns.get(section["label"], []))
        riff = list(theme) if theme else None
        for b, chord in enumerate(chords):
            start = (bar_index + b) * meter
            last_bar = b == n_bars - 1
            phrase_end = develop and b % 8 == 7 and not last_bar
            block = (bar_index + b) // 16
            progress = (b + 1) / n_bars
            bright = float(np.clip(0.2 + 0.8 * np.sin(np.pi * 0.5 * progress) * (0.5 + 0.5 * energy), 0.1, 1.0)) if develop else 1.0
            intro = develop and si == 0 and n_bars >= 8
            stage = int(4 * b / n_bars) if intro else 4   # 0: kick, 1: +hats, 2: +bass, 3: +chords, 4: all
            block_rng = np.random.default_rng([seed, block])
            hat_variant = int(block_rng.integers(3)) if develop else -1
            # Hard-hitting edits in long peak sections: two bars stripped to kick and bass, then all of it
            # back with a crash; some phrases end in a stutter of their last beat.
            long_peak = impact and energy >= 0.7 and n_bars >= 16 and not build
            strip = long_peak and b % 16 in (8, 9) and b + 2 < n_bars
            if long_peak and b % 16 == 10 and b + 1 < n_bars:
                notes.append(dict(part="crash", note=0, start=start, length=1.0, velocity=0.7))
            if long_peak and b % 16 == 15 and not last_bar and block_rng.random() < 0.6:
                notes.append(dict(part="stutter", note=0, start=start + 3, length=1.0, velocity=1.0))
            roll = impact and build and b >= n_bars - 2  # accelerating roll into the drop
            # Drums
            if drums_on:
                for part, hits in grid.items():
                    if part == "open_hat" and (energy < 0.45 or hat_variant == 0):  # -1: plain, keeps open hats
                        continue
                    if part in ("hat", "open_hat") and stage < 1:
                        continue
                    if part in ("snare", "clap") and stage < 2:
                        continue
                    if strip and part != "kick":
                        continue
                    for step, vel in hits.items():
                        if part == "hat" and (energy < 0.5 or hat_variant == 2) and step % 2:
                            continue
                        if part == "kick" and ((build and last_bar) or (phrase_end and block_rng.random() < 0.5 and step >= 12)):
                            continue
                        if (last_bar or phrase_end) and part in ("snare", "clap") and step >= 12 and energy > 0.55:
                            continue
                        jitter = rng.normal(0, 0.04)
                        offset = swing if step % 2 else 0.0
                        notes.append(dict(part=part, note=0, start=start + step * step_beats + offset,
                                          length=0.25, velocity=float(np.clip(vel * (0.75 + 0.35 * energy) + jitter, 0.1, 1))))
                if hat_variant == 1 and energy >= 0.6:
                    for k in range(16):
                        if k % 2:
                            notes.append(dict(part="hat", note=0, start=start + k * step_beats, length=0.1, velocity=0.18))
                if style.get("rolls") and energy > 0.5 and b % 4 == 3:
                    for k in range(6):
                        notes.append(dict(part="hat", note=0, start=start + 3 + k / 6, length=0.1, velocity=0.3 + 0.05 * k))
                fill = "snare" if "snare" in grid else "clap" if "clap" in grid else None
                if roll and fill:
                    # bar before the drop: 8ths; last bar: 16ths, then 32nds, rising, into the silent beat
                    times = [k * 0.5 for k in range(8)] if b == n_bars - 2 else [k * 0.25 for k in range(8)] + [2 + k * 0.125 for k in range(8)]
                    for k, at in enumerate(times):
                        notes.append(dict(part=fill, note=0, start=start + at, length=0.2,
                                          velocity=0.35 + 0.6 * (k + 1) / len(times) * (0.6 if b == n_bars - 2 else 1.0)))
                elif (last_bar or phrase_end) and energy > 0.55 and fill:
                    count = 8 if build and last_bar else 4
                    for k in range(count):
                        notes.append(dict(part=fill, note=0, start=start + meter - count * 0.25 + k * 0.25,
                                          length=0.2, velocity=0.45 + 0.5 * k / count))
            elif breakdown and b % 2 == 0:
                notes.append(dict(part="hat", note=0, start=start + 2, length=0.1, velocity=0.2))
            if chord is None:
                continue
            pcs = chord_tones(chord, key, mode, style["seventh"])
            voicing = _dub(chord) if style.get("vamp") else voice(pcs, previous_voicing)
            previous_voicing = voicing
            # Chords
            chord_style = "pad" if breakdown else style["chords"]
            if stage >= 3 and not strip:
                if chord_style == "stab":
                    offsets = (0.5, 2.5) if energy < 0.6 else (0.5, 1.5, 2.5, 3.5)
                    if develop and block_rng.random() < 0.5:
                        offsets = tuple(o + 0.25 for o in offsets[::2]) + offsets[1::2]
                    for offset in offsets:
                        for n in voicing:
                            notes.append(dict(part="stab", note=n, start=start + offset, length=0.3,
                                              velocity=0.5 + 0.3 * energy, params={"bright": round(bright, 1)} if develop else {}))
                elif chord_style == "keys":
                    for k, n in enumerate(voicing):
                        notes.append(dict(part="keys", note=n, start=start + k * 0.03, length=meter * 0.95, velocity=0.55 + 0.2 * energy))
                else:
                    sung = breakdown and style.get("choir")
                    if not sung or b % 2 == 0:
                        for n in voicing:
                            notes.append(dict(part="choir" if sung else "pad", note=n, start=start,
                                              length=meter * (2 if sung else 1), velocity=0.45 + 0.35 * energy))
            # Bass
            root = 36 + (chord[0] - 36) % 12
            fifth = root + 7
            line = style["bass_line"]
            if line == "offbeat":
                pattern = [(s + 0.5, 0.45, root) for s in range(meter)]
            elif line == "eighths":
                pattern = [(s * 0.5, 0.42, root + (12 if s % 4 == 3 else 0)) for s in range(meter * 2)]
            elif line == "walk":
                pattern = [(0, 1.4, root), (1.5, 0.45, root), (2.5, 1.2, fifth - 12 if fifth - 12 >= 28 else fifth)]
            elif line == "rolling":
                lift = 12 if (block % 2 or not develop) else 7
                pattern = [(k * 0.25, 0.2, root + (lift if k % 8 == 7 else 0)) for k in range(meter * 4) if k % 4]
            elif line == "808":
                pattern = [(0, 1.4, root), (1.5, 0.9, root), (2.75, 1.0, root)]
            else:
                pattern = [(0, meter, root)]
            if energy >= 0.2 and stage >= 2 and not breakdown:
                for offset, length, n in pattern:
                    notes.append(dict(part=style["bass"], note=n, start=start + offset, length=length, velocity=0.8 + 0.15 * energy))
            # Acid: the pattern mutates two steps every 8 bars; the filter follows the section sweep
            if acid and energy >= 0.5 and stage >= 4 and not breakdown and not strip:
                if b and b % 8 == 0:
                    for _ in range(2):
                        i = int(acid_rng.integers(16))
                        acid[i] = (None if acid[i][0] is not None else int(acid_rng.choice([0, 12, 7])), acid[i][1])
                acid_root = 36 + (chord[0] - 36) % 12 + 12
                lfo = 0.5 + 0.5 * np.sin(2 * np.pi * (bar_index + b) / 32)
                for k, (interval, accent) in enumerate(acid):
                    if interval is None:
                        continue
                    cutoff = round(float(np.clip(0.15 + 0.55 * bright + 0.25 * lfo, 0, 1)), 1)
                    notes.append(dict(part="acid", note=_in_scale(acid_root + interval, key, mode), start=start + k * 0.25, length=0.22,
                                      velocity=0.7, params={"cutoff": cutoff, "accent": accent}))
            home = 60 + (key - 60) % 12
            # Bell intro: before the drums carry the track, a bell sings the theme slowly, a note a beat.
            if theme and style.get("bell_intro") and develop and si == 0 and b % 2 == 0 and b >= 2:
                for j, (_, interval) in enumerate(riff):
                    notes.append(dict(part="bell", note=_in_scale(home + 12 + interval, key, mode),
                                      start=start + j, length=1.6, velocity=0.5))
            # Hook: the theme returns as written at each section and drifts a little every 8 bars;
            # in a breakdown it plays slow and long, one note per beat. In the second half of a long peak
            # it is re-phrased every three 16ths against the beat; in the climax a lead answers it upside down.
            poly = style.get("poly_hook") and long_peak and b % 16 >= 10
            if theme and style.get("hook") and stage >= 4 and not strip and (breakdown or energy >= style.get("hook_from", 0.55)):
                if b and b % 8 == 0:
                    riff = _mutate(riff, hook_rng)
                top = home + (12 if impact and si == climax and b >= n_bars // 2 else 0)
                if poly:
                    played = [(k, riff[(((bar_index + b) * 16 + k) // 3) % len(riff)][1])
                              for k in range(16) if ((bar_index + b) * 16 + k) % 3 == 0]
                else:
                    played = riff
                if style.get("answer") and si == climax and b % 2 == 1:
                    for step, interval in riff:
                        notes.append(dict(part="lead", note=_in_scale(home + 7 - interval, key, mode),
                                          start=start + ((step + 8) % 16) * step_beats, length=0.45, velocity=0.5))
                for step, interval in played:
                    if breakdown and step % 4:
                        continue
                    notes.append(dict(part=hook_voice, note=_in_scale(top + interval, key, mode),
                                      start=start + step * step_beats, length=1.6 if breakdown else 0.3,
                                      velocity=0.75 if step == 0 else 0.6,
                                      params={"bright": round(bright, 1)} if hook_voice in ("pluck", "lead") else {}))
            # Arpeggio: shape and octave change every 16 bars
            if style["arp"] and energy >= style.get("arp_from", 0.6) and stage >= 4 and not strip:
                shape = ARP_SHAPES[int(block_rng.integers(len(ARP_SHAPES)))] if develop else "up"
                octave = 12 if (not develop or block_rng.random() < 0.7) else 24
                pitches = _arp(voicing, shape, block_rng, meter * 4)
                for k, n in enumerate(pitches):
                    if breakdown and k % 2:
                        continue
                    notes.append(dict(part=style["arp"], note=n + octave, start=start + k * 0.25, length=0.22,
                                      velocity=0.4 + 0.2 * ((k % 4) == 0), params={"bright": round(bright, 1)} if develop else {}))
        # Melody
        if energy >= style.get("melody_from", 0.45) or style_name == "ambient":
            for n in _melody(section, chords, key, mode, seed, meter, energy):
                if style_name == "ambient" and rng.random() < 0.5:
                    continue
                n["part"] = style["melody"]
                n["start"] += bar_index * meter
                notes.append(n)
        for n in notes[section_start:]:
            n["energy"] = energy
        bar_index += n_bars
    if signature:
        starts = [b for b, _ in chapters]
        for n in notes:
            part = "hat" if n["part"] == "open_hat" else n["part"]
            if part in ("kick", "hat", "bass") or (part == "clap" and "clap" in signature):
                sound = _chapter(signature, chapters[max(0, int(np.searchsorted(starts, n["start"], "right")) - 1)][1], seed)
                own = sound[part] if n["part"] != "open_hat" else \
                    {k: v for k, v in sound["hat"].items() if k != "decay"}  # open hats keep their length
                n["params"] = {**own, **(n.get("params") or {})}
    return notes


DRUM_GROUP = ("kick", "clap", "snare", "hat", "open_hat")


def render(notes, tempo, style_name, seed=0, total_beats=None, drum_bus=None):
    style = STYLES[style_name]
    sig = _signature(seed, style) if style.get("journey") else {}  # the same seed arrange used
    style = {**style, **{k: sig[k] for k in ("lowpass", "reverb", "rumble") if k in sig}}
    part_gain = sig.get("gain", {})
    beat = 60.0 / tempo
    if total_beats is None:
        total_beats = max(n["start"] + n["length"] for n in notes)
    length = int((total_beats * beat + 3.0) * synth.SR)
    buses = {}
    cache = {}
    kicks = []
    sweeps = [n for n in notes if n["part"] == "sweep"]
    edits = [n for n in notes if n["part"] in ("gap", "stutter")]
    notes = [n for n in notes if n["part"] not in ("sweep", "gap", "stutter")]
    hits = {}
    for i, n in enumerate(notes):
        part = n["part"]
        seconds = n["length"] * beat
        params = n.get("params") or {}
        # Drums rotate through four takes (each its own noise), so repeats are not one copied sample.
        take = hits.setdefault(part, -1) + 1 if part in synth.DRUMS else 0
        hits[part] = take
        variant = take % 4
        key = (part, n["note"], round(seconds, 3),
               tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in params.items())), variant)
        if key not in cache:
            if "harmonics" in params:  # a voice rebuilt from measurements plays in this part's place
                sound = synth.timbre(n["note"], seconds, 1.0, seed + n["note"], **params)
            elif part == "riser":
                sound = synth.riser(seconds, seed + 5)
            elif part == "open_hat":
                sound = synth.hat(1.0, seed + 7 + 101 * variant, open_=True, **params)
            elif part == "kick" and style.get("kick_drive"):
                sound = synth.kick(1.0, seed + 4 + 101 * variant, **{"punch": 1.2, "length": 0.5, "drive": style["kick_drive"], **params})
            elif part in synth.DRUMS:
                sound = synth.VOICES[part](1.0, seed + len(part) + 101 * variant, **params)
            elif part == "bass":
                sound = synth.bass(n["note"], seconds, 1.0, seed + n["note"], bright=params.get("bright", style.get("bass_bright", 0.55)),
                                   sub=0.0 if style.get("rumble") else 0.7)
            else:
                sound = synth.VOICES[part](n["note"], seconds, 1.0, seed + n["note"], **params)
            cache[key] = sound.astype(np.float32)
        start = int(n["start"] * beat * synth.SR)
        bus = buses.setdefault(part, np.zeros(length, dtype=np.float32))
        synth.place(bus, cache[key], start, n["velocity"] * (0.45 + 0.55 * n.get("energy", 1.0)))
        if part == "kick":
            kicks.append(start)
    duck = None
    if style.get("sidechain") and kicks:
        duck = np.ones(length, dtype=np.float32)
        shape = 1 - style["sidechain"] * np.exp(-np.arange(int(0.25 * synth.SR)) / (0.08 * synth.SR))
        for k in kicks:
            end = min(length, k + len(shape))
            duck[k:end] = np.minimum(duck[k:end], shape[:end - k])
    for sw in sweeps:
        a, b = int(sw["start"] * beat * synth.SR), int((sw["start"] + sw["length"]) * beat * synth.SR)
        for part in buses:
            if part not in ("kick", "riser", "crash"):
                buses[part] = synth.rising_highpass(buses[part], a, b).astype(np.float32)
    dry = np.zeros((2, length), dtype=np.float32)
    send = np.zeros(length, dtype=np.float32)
    kick_bus = buses.get("kick")
    if drum_bus and any(p in buses for p in DRUM_GROUP):
        # The drums go through one bus, like a producer's drum group: the EQ fitted to the reference drums,
        # then the clipper that gives them the references' punch. Panning is dropped: a techno kit sits centre.
        from . import drumlab
        group = sum(buses.pop(p) * PARTS[p][0] * part_gain.get(p, 1.0) for p in DRUM_GROUP if p in buses)
        buses["drums"] = drumlab.apply_bus(group, drum_bus).astype(np.float32)
    for part, bus in buses.items():
        gain, position, reverb = PARTS[part] if part != "drums" else (1.0, 0.0, 0.08)
        gain *= part_gain.get(part, 1.0)
        if duck is not None and part in ("pad", "bass", "pluck", "keys", "stab", "acid"):
            bus = bus * duck
        dry += synth.pan(bus * gain, position)
        send += bus * gain * reverb
    if style.get("rumble") and kick_bus is not None:
        # The techno rumble: the kick's reverb tail, kept below 150 Hz and pumped by the kick.
        ir, _ = synth.reverb_ir(1.6, seed + 11)
        tail = synth.convolve(kick_bus, ir)[:length]
        tail = synth.spectral_filter(tail, low=30, high=90) * style["rumble"] * 4
        if duck is not None:
            tail = tail * duck
        dry += synth.pan(tail, 0)
    if style.get("crackle"):
        rng = np.random.default_rng(seed)
        crackle = np.zeros(length, dtype=np.float32)
        pops = rng.integers(0, length, size=int(length / synth.SR * 9))
        crackle[pops] = rng.uniform(-0.4, 0.4, size=len(pops))
        crackle += synth.noise((length + 1) / synth.SR, seed)[:length] * 0.004
        dry += synth.pan(synth.spectral_filter(crackle, low=800, high=7000), 0) * 0.5
    if send.any():
        ir_left, ir_right = synth.reverb_ir(2.2 + 2.5 * style["reverb"], seed)
        wet = np.stack([synth.convolve(send, ir_left)[:length], synth.convolve(send, ir_right)[:length]])
        dry += wet * (0.6 + style["reverb"])
    if style.get("lowpass"):
        dry = np.stack([synth.spectral_filter(ch, high=style["lowpass"]) for ch in dry])
    for e in sorted(edits, key=lambda e: e["start"]):
        a, b = int(e["start"] * beat * synth.SR), int((e["start"] + e["length"]) * beat * synth.SR)
        dry = synth.gap(dry, a, b) if e["part"] == "gap" else synth.stutter(dry, a, b, beat / 4)
    return synth.master(dry, width=style.get("width", 1.0))


# Plans from scratch ----------------------------------------------------------

PROGRESSIONS = {
    "major": [[0, 4, 5, 3], [0, 5, 3, 4], [5, 3, 0, 4], [0, 3, 4, 4], [0, 3, 5, 4], [3, 4, 0, 5], [0, 0, 3, 4]],
    "minor": [[0, 5, 2, 6], [0, 3, 4, 0], [0, 6, 5, 6], [0, 5, 3, 4], [0, 2, 6, 5], [5, 6, 0, 0]],
}
FORMS = [
    [("A", 4, .25), ("B", 8, .55), ("C", 8, .9), ("B", 8, .55), ("C", 8, .9), ("D", 4, .3)],
    [("A", 8, .35), ("B", 8, .8), ("A", 8, .35), ("B", 8, .85), ("C", 8, .55), ("B", 8, .9)],
    [("A", 4, .2), ("B", 16, .6), ("C", 8, .95), ("B", 8, .6), ("C", 8, .95)],
    [("A", 8, .5), ("B", 8, .85), ("A", 8, .5), ("B", 8, .85)],
]


def random_plan(rng):
    mode = str(rng.choice(["major", "minor"]))
    key = int(rng.integers(12))
    triads = diatonic(key, mode)
    form = FORMS[int(rng.integers(len(FORMS)))]
    progressions = {}
    sections = []
    for label, bars, energy in form:
        if label not in progressions:
            prog = PROGRESSIONS[mode][int(rng.integers(len(PROGRESSIONS[mode])))]
            progressions[label] = [triads[d] for d in prog]
        chords = [progressions[label][i % 4] for i in range(bars)]
        sections.append({"label": label, "energy": energy, "chords": chords})
    return {"key": key, "mode": mode, "meter": 4, "sections": sections}

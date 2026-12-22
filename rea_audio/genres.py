"""Ten genres an engine can be asked for, each with its own form, harmony, tempo and sound.

A genre is a plan in itself: no reference track is needed, so nothing inherits another genre's shape.
Styles describe sound only: no artist or song names.

The ten combine what was growing or most streamed in 2026 (docs/genres.md has the figures and sources).
"""
import random

SONG = [("intro", 4, .3), ("verse", 16, .5), ("pre", 8, .65), ("chorus", 16, .9), ("verse", 16, .55),
        ("pre", 8, .7), ("chorus", 16, .95), ("bridge", 8, .4), ("chorus", 16, 1.0), ("outro", 4, .35)]
SLOW = [("intro", 4, .3), ("verse", 8, .5), ("pre", 4, .65), ("chorus", 8, .85), ("verse", 8, .55), ("pre", 4, .7),
        ("chorus", 8, .9), ("bridge", 8, .4), ("chorus", 16, 1.0), ("outro", 4, .35)]
RAP = [("intro", 4, .35), ("chorus", 8, .85), ("verse", 16, .65), ("chorus", 8, .9), ("verse", 16, .7),
       ("bridge", 8, .4), ("chorus", 16, .95), ("outro", 4, .3)]
CLUB = [("intro", 16, .4), ("groove", 16, .65), ("breakdown", 8, .35), ("build", 8, .7), ("drop", 32, .95),
        ("breakdown", 16, .3), ("build", 8, .75), ("drop", 32, 1.0), ("outro", 16, .45)]
BASS = [("intro", 16, .3), ("build", 16, .65), ("drop", 32, 1.0), ("breakdown", 16, .3), ("build", 16, .7),
        ("drop", 32, .95), ("outro", 8, .35)]
# The kick never leaves: energy moves by layers and filters, not by breakdowns.
STEADY = [("intro", 12, .68), ("roll", 24, .8), ("peak", 24, .9), ("strip", 12, .74), ("roll", 24, .86), ("strip", 16, .72),
          ("peak", 32, .92), ("roll", 16, .84), ("outro", 12, .64)]

# Progressions are (semitones above the key, quality), one chord per bar.
m, M = "min", "maj"
GENRES = {
    "hiphop": dict(
        tempo=(78, 94), mode="minor", form=RAP, lufs=-10,
        sound=["modern hip-hop beat", "deep sub 808", "crisp snare on two and four", "swung hi-hats with rolls",
               "dusty sampled-sounding keys", "head-nodding pocket"],
        chords=[[(0, m), (0, m), (8, M), (7, m)], [(0, m), (5, m), (8, M), (10, M)]]),
    "pop": dict(
        tempo=(100, 122), mode="major", form=SONG, lufs=-9,
        sound=["bright modern pop", "punchy drums", "warm synth bass", "catchy synth hook", "layered claps", "polished mix"],
        chords=[[(0, M), (7, M), (9, m), (5, M)], [(9, m), (5, M), (0, M), (7, M)]]),
    "rock": dict(
        tempo=(112, 148), mode="major", form=SONG, lufs=-9,
        sound=["driving alternative rock", "live drum kit", "overdriven electric guitars", "picked bass guitar",
               "big open chorus", "room ambience"],
        chords=[[(0, M), (0, M), (5, M), (7, M)], [(9, m), (5, M), (0, M), (7, M)]]),
    "reggaeton": dict(
        tempo=(88, 100), mode="minor", form=RAP, lufs=-8,
        sound=["reggaeton", "dembow rhythm", "round sub bass", "plucked melodic synth", "nylon guitar accents",
               "latin percussion", "warm summer night"],
        chords=[[(0, m), (8, M), (3, M), (10, M)], [(5, m), (0, m), (7, M), (0, m)]]),
    "country": dict(
        tempo=(76, 116), mode="major", form=SLOW, lufs=-10,
        sound=["modern country", "acoustic guitar strumming", "pedal steel guitar", "fiddle", "live drums",
               "warm electric bass", "open road feel"],
        chords=[[(0, M), (5, M), (0, M), (7, M)], [(0, M), (9, m), (5, M), (7, M)]]),
    "rnb": dict(
        tempo=(64, 88), mode="minor", form=SLOW, lufs=-11,
        sound=["smooth contemporary r&b", "electric piano with extended chords", "soft sub bass", "finger snaps",
               "laid-back drums behind the beat", "silky pads", "late night mood"],
        chords=[[(8, M), (7, m), (0, m), (0, m)], [(5, m), (10, M), (3, M), (8, M)]]),
    "house": dict(
        tempo=(121, 128), mode="minor", form=CLUB, lufs=-8,
        sound=["tech house", "bouncing bassline", "four-on-the-floor kick", "shuffled offbeat hats", "congas and claps",
               "chopped organ stabs", "groovy and playful"],
        chords=[[(0, m), (0, m), (0, m), (10, M)], [(0, m), (3, M), (5, m), (5, m)]]),
    "hypnotic": dict(
        tempo=(118, 128), mode="minor", form=STEADY, lufs=-9.5,
        avoid=["breakdown", "beatless section", "big riser", "chord progression", "festival lead", "shimmering wide highs",
               "bells", "cowbell", "metallic percussion"],
        sound=["hypnotic techno", "relentless four-on-the-floor kick from start to end", "mono sub rumble", "one-note rolling bassline",
               "short dark synth motif that keeps returning", "dark warehouse", "dry and tight mix", "small percussion changes every bar"],
        chords=[[(0, m)]] * 2),  # one chord throughout
    "ukgarage": dict(
        tempo=(130, 136), mode="minor", form=CLUB, lufs=-8,
        sound=["uk garage", "shuffled two-step drums", "skippy swung hats", "warm warping bassline",
               "soulful chord stabs", "crisp rimshots", "airy pads"],
        chords=[[(0, m), (8, M), (5, m), (7, m)], [(8, M), (10, M), (0, m), (0, m)]]),
    "dubstep": dict(
        tempo=(138, 144), mode="minor", form=BASS, lufs=-7,
        sound=["dubstep", "half-time drums", "huge growling wobble bass", "deep sub", "heavy snare on three",
               "cinematic tension", "wide metallic textures"],
        chords=[[(0, m), (0, m), (8, M), (8, M)], [(0, m), (0, m), (10, M), (0, m)]]),
    "bailefunk": dict(
        tempo=(128, 134), mode="minor", form=RAP, lufs=-7,
        sound=["brazilian funk", "syncopated tamborzao-style drums", "distorted 808 hits", "sparse percussive groove",
               "cowbell and conga patterns", "short brass stabs", "raw street party energy"],
        chords=[[(0, m), (0, m), (0, m), (7, m)], [(0, m), (0, m), (10, M), (8, M)]]),
}

# What each kind of section asks for. Songs and clubs share the names, not the words.
ROLES = {
    "intro": ("Intro", ["sparse opening", "main motif hinted"], "a few elements set the mood"),
    "verse": ("Verse", ["restrained groove", "space in the mix"], "the groove settles, with room to breathe"),
    "pre": ("Pre-Chorus", ["rising tension", "added layers"], "lifts toward the chorus"),
    "chorus": ("Chorus", ["full arrangement", "main hook", "biggest melody"], "the hook lands with everything in"),
    "bridge": ("Bridge", ["stripped back", "new melodic idea"], "a change of scene before the last chorus"),
    "build": ("Build", ["rising tension", "filter opening", "drum fill"], "tension rises into the drop"),
    "drop": ("Drop", ["full energy", "bass takes the lead", "main hook"], "the full groove hits"),
    "groove": ("Groove", ["steady groove", "percussion variations"], "the groove rolls on and keeps changing"),
    "roll": ("Roll", ["kick keeps going", "hypnotic loop", "percussion changes every bar"], "the loop rolls, one small detail changes each bar"),
    "strip": ("Strip Back", ["kick keeps going", "filtered loop", "fewer layers"], "layers thin out but the kick never stops"),
    "peak": ("Peak", ["kick keeps going", "full pressure", "tense modulated synth", "driving hats"], "every layer in, pressure without a drop"),
    "breakdown": ("Breakdown", ["drums drop out", "chords and atmosphere"], "the drums leave and the chords open up"),
    "outro": ("Outro", ["elements fade out"], "layers leave one by one"),
}


def plan(name, seed=1, tempo=None, key=None, mode=None):
    """A realized plan for one genre: the same seed gives the same key, tempo and progressions."""
    g = GENRES[name]
    rng = random.Random(f"{name}-{seed}")
    low, high = g["tempo"]
    tempo = float(tempo or rng.randint(low, high))
    key = rng.randrange(12) if key is None else key
    mode = mode or g["mode"]
    main, other = rng.sample(g["chords"], 2)
    contrast = {"bridge", "breakdown", "pre"}
    sections = []
    for role, bars, energy in g["form"]:
        loop = other if role in contrast else main
        if mode != g["mode"]:  # move the progression to the other mode's own chords, by scale degree
            loop = [_other_mode(c, g["mode"]) for c in loop]
        chords = [((key + step) % 12, quality) for step, quality in (loop * bars)[:bars]]
        sections.append({"label": role, "role": role, "energy": energy, "chords": chords})
    return {"key": key, "mode": mode, "tempo": tempo, "meter": 4, "sections": sections}


SCALE = {"major": [(0, M), (2, m), (4, m), (5, M), (7, M), (9, m)], "minor": [(0, m), (2, m), (3, M), (5, m), (7, m), (8, M)]}


def _other_mode(chord, mode):
    steps = [s for s, _ in SCALE[mode]]
    nearest = min(range(len(steps)), key=lambda i: abs(steps[i] - chord[0]))
    return SCALE["minor" if mode == "major" else "major"][nearest]

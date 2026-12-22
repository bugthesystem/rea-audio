"""Standard MIDI File (type 1) writer for arrangements: one track per part."""

import struct

PPQ = 480
GM_PROGRAMS = {"bass": 38, "sub808": 38, "pad": 89, "keys": 4, "pluck": 45, "lead": 80, "bell": 14, "stab": 81, "acid": 87, "riser": 122,
               "mids": 81, "chords": 89}
GM_DRUMS = {"kick": 36, "snare": 38, "clap": 39, "hat": 42, "open_hat": 46, "crash": 49, "boom": 35}


def _varlen(value):
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def _track(events):
    """events: (tick, bytes) pairs; returns an MTrk chunk."""
    data = bytearray()
    last = 0
    for tick, message in sorted(events, key=lambda item: (item[0], item[1][0] & 0xF0 != 0x80)):
        data += _varlen(tick - last) + message
        last = tick
    data += b"\x00\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + bytes(data)


AUTOMATION = {"sweep", "gap", "stutter"}


def write(path, notes, tempo, meter=4, title="rea-audio", tempos=(), markers=(), pickup=0):
    """notes: dicts with part, note, start and length in beats, velocity 0..1. `tempos` [(beat, bpm)] replaces the
    single tempo, `markers` [(beat, text)] names places, `pickup` is the length in beats of a shorter first bar."""
    tempo_us = int(round(60_000_000 / tempo))
    name = title.encode("utf-8")[:120]
    conductor = [
        (0, b"\xff\x03" + _varlen(len(name)) + name),
        (0, bytes([0xFF, 0x58, 0x04, pickup or meter, 2, 24, 8])),
    ]
    if pickup:
        conductor.append((pickup * PPQ, bytes([0xFF, 0x58, 0x04, meter, 2, 24, 8])))
    for beat, bpm in tempos or [(0, tempo)]:
        us = int(round(60_000_000 / bpm)) if tempos else tempo_us
        conductor.append((int(round(beat * PPQ)), b"\xff\x51\x03" + min(us, 0xFFFFFF).to_bytes(3, "big")))
    for beat, text in markers:
        text = text.encode("utf-8")[:120]
        conductor.append((int(round(beat * PPQ)), b"\xff\x06" + _varlen(len(text)) + text))
    tracks = [_track(conductor)]
    notes = [n for n in notes if n["part"] not in AUTOMATION]  # edits to the mix, not notes
    parts = sorted({n["part"] for n in notes}, key=lambda p: (p in GM_DRUMS, p))
    channel = 0
    drum_events = []
    for part in parts:
        is_drum = part in GM_DRUMS
        ch = 9 if is_drum else channel
        events = [] if not is_drum else drum_events
        if not is_drum:
            label = part.encode()
            events.append((0, b"\xff\x03" + _varlen(len(label)) + label))
            events.append((0, bytes([0xC0 | ch, GM_PROGRAMS.get(part, 0)])))
            channel = channel + 1 if channel + 1 != 9 else 10
        for n in notes:
            if n["part"] != part:
                continue
            pitch = GM_DRUMS[part] if is_drum else int(n["note"])
            on = int(round(n["start"] * PPQ))
            off = on + max(1, int(round(n["length"] * PPQ)))
            vel = max(1, min(127, int(round(n["velocity"] * 127))))
            events.append((on, bytes([0x90 | ch, pitch, vel])))
            events.append((off, bytes([0x80 | ch, pitch, 0])))
        if not is_drum:
            tracks.append(_track(events))
    if drum_events:
        drum_events.insert(0, (0, b"\xff\x03\x05drums"))
        tracks.append(_track(drum_events))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), PPQ)
    with open(path, "wb") as handle:
        handle.write(header + b"".join(tracks))

"""Build the website's hero data, stem audio, logo and README banner from a real breakdown.

    rea-audio decompose track.mp3 -o out/site-undertow --stems
    python scripts/build_site_art.py track.mp3 out/site-undertow

One turn of the disc is 32 bars. Every ring is drawn from what rea-audio measured.
"""
import base64, json, math, re, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path
import numpy as np

SR, FIRST_BAR, BARS = 44100, 8, 32
DOCS = Path(__file__).resolve().parent.parent / "docs"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def load(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def rms(x, n):
    edges = np.linspace(0, len(x), n + 1).astype(int)
    return np.array([np.sqrt(np.mean(x[a:b] ** 2) + 1e-12) for a, b in zip(edges, edges[1:])])


def spectrum(x, columns, bands):
    size, mono = 4096, x.mean(1)
    pad = np.pad(mono, size // 2)
    freqs, edges = np.fft.rfftfreq(size, 1 / SR), np.geomspace(30, 16000, bands + 1)
    masks = [(freqs >= a) & (freqs < b) for a, b in zip(edges, edges[1:])]
    centres = np.sqrt(edges[:-1] * edges[1:])
    masks = [m if m.any() else np.arange(len(freqs)) == np.argmin(abs(freqs - c)) for m, c in zip(masks, centres)]
    out = np.zeros((columns, bands))
    for i in range(columns):
        at = int((i + .5) * len(mono) / columns)
        power = abs(np.fft.rfft(pad[at:at + size] * np.hanning(size))) ** 2
        out[i] = [power[m].sum() for m in masks]
    return 10 * np.log10(out + 1e-9), centres


def short_term(path, start, length, n):
    log = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    rows = [(float(a), float(b)) for a, b in re.findall(r"t:\s*([\d.]+).*?S:\s*(-?[\d.]+)", log)]
    t, v = zip(*rows)
    return np.interp(start + np.arange(n) / n * length, t, v)


def build(track, package):
    music = json.loads((package / "breakdown.json").read_text())["music"]
    bars = music["bars"][FIRST_BAR:FIRST_BAR + BARS]
    start, end = bars[0]["start"], bars[-1]["end"]
    cut = lambda x: x[round(start * SR):round(end * SR)]
    stems = {p.stem: cut(load(p)) for p in (package / "stems").rglob("*.wav")}
    parts = {"drums": stems["drums"], "bass": stems["bass"], "other": stems["other"] + stems["vocals"]}

    (DOCS / "audio").mkdir(exist_ok=True)
    ramp = np.minimum(1, np.minimum(np.arange(len(parts["bass"])), np.arange(len(parts["bass"]))[::-1]) / 220)[:, None]
    for name, x in parts.items():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-b:a", "128k",
                        str(DOCS / "audio" / f"{name}.mp3")], input=(x * ramp * .8).astype(np.float32).tobytes(), check=True)

    db, centres = spectrum(cut(load(track)), 1024, 28)
    level = np.clip((db - db.max() + 60) / 60, 0, 1)
    place = lambda t: round((t - start) / (end - start), 5)
    data = {
        "track": "Undertow", "seconds": round(end - start, 4), "bars": BARS, "firstBar": FIRST_BAR + 1,
        "bpm": music["tempo"]["bpm"],
        "stems": {k: [round(float(v), 1) for v in 20 * np.log10(rms(x, 2048))] for k, x in parts.items()},
        "lufs": [round(float(v), 1) for v in short_term(track, start, end - start, 512)],
        "spectrum": ["".join(str(int(v * 9.99)) for v in row) for row in level],
        "hz": [round(float(c)) for c in centres],
        "beats": [place(b) for b in music["beats"] if start - .01 <= b < end - .01],
        "barStarts": [place(b["start"]) for b in bars],
        "chords": [NAMES[b["chord"][0]] + ("m" if b["chord"][1] == "min" else "") if b["chord"] else "" for b in bars],
        "sections": [{"label": s["label"], "energy": s["energy"], "from": max(0, place(s["start"])), "to": min(1, place(s["end"]))}
                     for s in music["sections"] if s["end"] > start + .01 and s["start"] < end - .01],
    }
    (DOCS / "data").mkdir(exist_ok=True)
    (DOCS / "data" / "undertow.json").write_text(json.dumps(data, separators=(",", ":")))
    return data


def polar(r, turn):
    a = math.pi - 2 * math.pi * turn
    return f"{r * math.cos(a):.1f} {r * math.sin(a):.1f}"


def arc(r, a, b):
    return f"M{polar(r, a)}A{r:.1f} {r:.1f} 0 {int(b - a > .5)} 0 {polar(r, b)}"


def bar_height(db):
    x = np.array(db)
    return np.clip((x - x.max() + 36) / 36, .03, 1)


def ring(R, mid, half, values):
    """A closed band whose thickness follows the values, as one filled shape."""
    n = len(values)
    edge = lambda sign: "L".join(polar(R * (mid + sign * half * v), (i + .5) / n) for i, v in enumerate(values))
    return f"M{edge(1)}ZM{edge(-1)}Z"


def blend(stops, v):
    x = min(max(v, 0), .9999) * (len(stops) - 1)
    a, b = (np.array([int(stops[int(x) + k][i:i + 2], 16) for i in (1, 3, 5)]) for k in (0, 1))
    return "#" + "".join(f"{int(round(n)):02x}" for n in a + (b - a) * (x % 1))


def disc(d, R):
    out = []
    for s in d["sections"]:
        w = R * (.006 + .03 * s["energy"])
        out.append(f'<path d="{arc(R * .965, s["from"] + .002, s["to"] - .002)}" stroke="{LAYER["sections"]}" stroke-width="{w:.1f}"/>')
    ticks = lambda ts, a, b: "".join(f"M{polar(R * a, t)}L{polar(R * b, t)}" for t in ts)
    out.append(f'<path d="{ticks(d["beats"], .885, .9)}" stroke="{TEXT}" stroke-opacity=".5" stroke-width="1.2"/>')
    out.append(f'<path d="{ticks(d["barStarts"], .885, .925)}" stroke="{TEXT}" stroke-width="1.8"/>')
    fill = lambda path, tone: out.append(f'<path fill-rule="evenodd" d="{path}" fill="{tone}"/>')
    level = [min(1, max(0, (v + 22) / 14)) for v in d["lufs"]]
    pts = [polar(R * (.79 + .075 * v), i / 512) for i, v in enumerate(level)]
    fill(f'M{"L".join(pts)}ZM{"L".join(polar(R * .787, i / 180) for i in range(180))}Z', LAYER["loudness"])
    for name, mid, half in (("drums", .7175, .0575), ("bass", .6075, .0425), ("other", .5175, .0375)):
        fill(ring(R, mid, half, bar_height(np.array(d["stems"][name]).reshape(-1, 2).max(1))), LAYER[name])
    groups = {}
    grid = np.array([[int(v) for v in row] for row in d["spectrum"]]).reshape(256, 4, 14, 2).mean((1, 3))
    for i, row in enumerate(grid):
        for k, v in enumerate(row):
            if v >= 1:
                r = R * (.275 + .185 * (k + .5) / 14)
                groups.setdefault(int(v), []).append(f"M{polar(r, i / 256)}L{polar(r, (i + 1.1) / 256)}")
    for v, paths in groups.items():
        out.append(f'<path d="{"".join(paths)}" stroke="{blend(HEAT, v / 9)}" stroke-width="{R * .185 / 14 * .84:.2f}"/>')
    return "".join(out)


def font(family, text):
    url = "https://fonts.googleapis.com/css2?family=" + family.replace(" ", "+") + "&text=" + urllib.parse.quote("".join(sorted(set(text))))
    css = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 Chrome/130"})).read().decode()
    src = re.search(r"url\((.*?)\)", css).group(1)
    return base64.b64encode(urllib.request.urlopen(src).read()).decode()


PINE, TEXT = "#0b2b2c", "#f4f3e8"
LAYER = {"sections": "#f3b8c6", "loudness": "#5fae9b", "drums": "#ffd9a0", "bass": "#ff9e80", "other": "#b7dcf2"}
HEAT = ["#0f3a3b", "#1f6664", "#5fae9b", "#cfe8b4", "#fff3c4"]


def mark(colours, needle):
    """The logo: three layers of one disc, read at the needle."""
    a, b, c = colours
    return (f'<g fill="none" stroke-linecap="round" stroke-width="7"><path d="{arc(43, .06, .94)}" stroke="{a}"/>'
            f'<path d="{arc(28.5, .09, .70)}" stroke="{b}"/><path d="{arc(14, .16, .52)}" stroke="{c}"/>'
            f'<path d="M-47 0H0" stroke="{needle}" stroke-width="4"/><circle r="5.5" fill="{needle}"/></g>')


def art(d):
    img = DOCS / "img"
    colours = LAYER["drums"], LAYER["bass"], LAYER["other"]
    logo = mark(colours, TEXT)
    (img / "logo.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-64 -64 128 128"><rect x="-64" y="-64" width="128" height="128" rx="30" fill="{PINE}"/>{logo}</svg>')
    lines = ["Take any track apart.", "Build a new one from what you find."]
    serif, R = font("Instrument Serif", "rea-audio" + "".join(lines)), 430
    (img / "banner.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 560" role="img" aria-label="rea-audio. {" ".join(lines)}">'
        f'<style>@font-face{{font-family:S;src:url(data:font/woff2;base64,{serif})}}text{{font-family:S,Georgia,serif;fill:{TEXT}}}'
        f'.d{{animation:t {d["seconds"]:.2f}s linear infinite}}@keyframes t{{to{{transform:rotate(360deg)}}}}'
        f'@media(prefers-reduced-motion:reduce){{.d{{animation:none}}}}</style>'
        f'<clipPath id="k"><rect width="1280" height="560" rx="28"/></clipPath><g clip-path="url(#k)">'
        f'<rect width="1280" height="560" fill="{PINE}"/>'
        f'<g transform="translate(1010 300)"><g class="d" fill="none">{disc(d, R)}</g>'
        f'<path d="M-{R + 26} 0H-{R * .25:.0f}" stroke="{TEXT}" stroke-width="1.5"/><circle cx="-{R + 26}" r="5" fill="{TEXT}"/></g>'
        f'<g transform="translate(100 104) scale(.62)">{logo}</g><text x="146" y="118" font-size="44">rea-audio</text>'
        f'<text x="66" y="425" font-size="66" letter-spacing="-1">{lines[0]}</text>'
        f'<text x="68" y="478" font-size="32">{lines[1]}</text></g></svg>')


if __name__ == "__main__":
    art(build(Path(sys.argv[1]), Path(sys.argv[2])))

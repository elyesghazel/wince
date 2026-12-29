"""Draws assets/example.svg: the waveform of examples/broken.mp3 and what wince hears in it, as it really answers."""

from pathlib import Path

import numpy as np

from wince import ear
from wince.cli import line, span

ROOT = Path(__file__).parents[1]
CLIP = "examples/broken.mp3"
LEFT, RIGHT, MIDDLE, TALL, BARS = 32, 728, 122, 40, 174


def draw(duration, faults, x):
    level = np.sqrt([np.mean(b**2) for b in np.array_split(x, BARS)])
    level = level / level.max()
    at = lambda s: LEFT + (RIGHT - LEFT) * s / duration
    rows = [line(f) for f in faults]
    tall = 214 + 30 * len(rows)
    yield (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{tall}" viewBox="0 0 760 {tall}" role="img" '
        f'aria-label="wince {CLIP}: {"; ".join(rows)}">'
    )
    card = f'<rect x="1" y="1" width="758" height="{tall - 2}" rx="10"'
    yield card + ' fill="#0d1117" stroke="#30363d" stroke-width="2"/>'
    for f in faults:
        a, b = at(f.start), max(at(f.end), at(f.start) + 4)
        yield f'<rect x="{a - 4:.1f}" y="70" width="{b - a + 8:.1f}" height="104" rx="4" fill="#ff5c86" opacity=".14"/>'
    for i, v in enumerate(level):
        s = (i + 0.5) * duration / BARS
        bad = any(f.start - 0.07 <= s <= f.end + 0.07 for f in faults)
        h = max(1.5, TALL * float(v))
        color = "#ff5c86" if bad else "#6e7681"
        bar = f'<rect x="{at(s) - 1.2:.1f}" y="{MIDDLE - h:.1f}" width="2.4" height="{2 * h:.1f}"'
        yield bar + f' rx="1" fill="{color}"/>'
    yield (
        "<g font-family=\"ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace\" "
        'font-size="17" fill="#e6edf3" style="white-space:pre">'
    )
    yield f'<text x="{LEFT}" y="44"><tspan fill="#8b949e">$ </tspan>wince {CLIP}</text>'
    for i, f in enumerate(faults):
        yield (
            f'<text x="{LEFT}" y="{212 + 30 * i}" xml:space="preserve"><tspan fill="#ff5c86">{span(f)}</tspan>'
            f'  {f.message}  <tspan fill="#8b949e">{f.confidence:.0%}</tspan></text>'
        )
    yield "</g></svg>"


if __name__ == "__main__":
    duration, faults = ear.hear(ROOT / CLIP)
    x = np.concatenate(list(ear.decode(ROOT / CLIP)))
    (ROOT / "assets/example.svg").write_text("\n".join(draw(duration, faults, x)) + "\n")

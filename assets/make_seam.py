"""Draws docs/seam.svg: how alike two moments are, by the time between them, on one side of a cut and across it."""

from pathlib import Path

import numpy as np

FPS, BEAT, SLIP = 50, 25, 9  # 20 ms frames, 120 bpm, a cut that is 180 ms off


def drums(slip):
    rng = np.random.default_rng(1)
    x = np.zeros((600, 3))
    for i in range(-1, 26):
        at = i * BEAT + (slip if i * BEAT >= 300 else 0)
        for band, offset in ((i % 2, 0), (2, 0), (2, 12)):  # kick or snare on the beat, hi-hat twice as fast
            for k, level in enumerate((1.0, 0.6, 0.25)):
                if 0 <= at + offset + k < 600:
                    x[at + offset + k, band] += level
    return x + 0.05 * rng.standard_normal(x.shape)


def curves(x):
    x = (x - x.mean(0)) / x.std(0) / 3**0.5
    same = [np.mean([x[u] @ x[u + g] for u in range(100, 300 - g)]) for g in range(1, 101)]
    across = [np.mean([x[u] @ x[u + g] for u in range(300 - g, 300)]) for g in range(1, 101)]
    return same, np.convolve(np.pad(across, 1, mode="edge"), np.ones(3) / 3, "valid")


def path(y, left):
    return "M" + " L".join(f"{left + 3.2 * i:.1f} {150 - 90 * float(v):.1f}" for i, v in enumerate(y) if i > 7)


out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 236" '
    'font-family="ui-monospace, monospace" font-size="13">'
]
out.append("<title>On the beat both curves peak at the same gaps, off the beat they do not</title>")
for left, slip, title in ((30, 0, "cut on the beat"), (410, SLIP, "cut off the beat, 180 ms")):
    same, across = curves(drums(slip))
    out.append(f'<text x="{left}" y="22" fill="#8b949e" font-weight="bold">{title}</text>')
    out.append(f'<path d="M{left} 180H{left + 320}" stroke="#8b949e" stroke-opacity=".5"/>')
    for s in (0.5, 1, 1.5, 2):
        x = left + 3.2 * (s * FPS - 1)
        out.append(f'<path d="M{x:.1f} 40V180" stroke="#8b949e" stroke-opacity=".3" stroke-dasharray="2 4"/>')
        out.append(f'<text x="{x:.1f}" y="197" fill="#8b949e" text-anchor="middle">{s:g} s</text>')
    out.append(f'<path d="{path(same, left)}" fill="none" stroke="#8b949e" stroke-width="2"/>')
    out.append(f'<path d="{path(across, left)}" fill="none" stroke="#e0245e" stroke-width="2.5"/>')
out.append(
    '<path d="M30 222h22" stroke="#8b949e" stroke-width="2"/>'
    '<text x="60" y="226" fill="#8b949e">same side of the cut</text>'
)
out.append(
    '<path d="M250 222h22" stroke="#e0245e" stroke-width="2.5"/>'
    '<text x="280" y="226" fill="#8b949e">across the cut</text>'
)
out.append('<text x="730" y="226" fill="#8b949e" text-anchor="end">time between two sounds</text></svg>')
(Path(__file__).parents[1] / "docs/seam.svg").write_text("\n".join(out) + "\n")

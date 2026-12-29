"""Self-check of the fault generator on sounds we can compute by hand. Part of pytest."""

import numpy as np

from faults import BEAT, FAULTS, FPS, IGNORE, SR, brightness, cut, harmless_eq, harsh_eq, make
from wince import ear


def clicks(period, seconds=30):
    x, beats = np.zeros(int(seconds * SR), np.float32), np.arange(0.5, seconds - 0.2, period)
    for b in beats:
        x[int(b * SR) : int(b * SR) + 200] = np.hanning(200)
    return x, beats


def onsets(x):
    i = np.flatnonzero(x > 0.9)
    return i[np.insert(np.diff(i) > 1000, 0, True)] / SR


def test_cut():
    rng = np.random.default_rng(0)
    x, beats = clicks(0.5)
    for off in (True, False):
        for _ in range(200):
            y, at, kept = cut(x, beats, 12 * SR, rng, off)
            assert len(y) == 12 * SR and 2.5 <= at <= 9.5
            t = onsets(y)
            # the beat labels follow the cut
            assert all(min(abs(kept - o)) < 0.02 for o in t if abs(o - at) > 0.1 and 0.1 < o < 11.9)
            phase = lambda s: np.angle(np.exp(2j * np.pi * s / 0.5).mean()) / (2 * np.pi)
            slip = abs((phase(t[t > at + 0.1]) - phase(t[t < at - 0.1]) + 0.5) % 1 - 0.5)
            assert (slip > 0.17) if off else (slip < 0.03), (off, slip)


def test_eq():
    rng = np.random.default_rng(1)
    # noise as dull as an audiobook voice
    x = np.cumsum(rng.standard_normal(4 * SR)) * 0.01
    x = x - np.convolve(x, np.ones(400) / 400, "same") + 0.01 * rng.standard_normal(4 * SR)
    on = np.ones(4 * FPS, bool)
    bad = [harsh_eq(x, on, rng) for _ in range(100)]
    assert sum(b is not None for b in bad) > 50
    assert all(brightness(b, on) >= 0 for b in bad if b is not None)
    assert all(brightness(harmless_eq(x, on, rng), on) <= -4 for _ in range(100)), brightness(x, on)


class Fake:
    def __init__(self):
        self.r = np.random.default_rng(3)
        self.x, self.b = clicks(0.5)
        self.x = self.x + 0.01 * self.r.standard_normal(len(self.x)).astype(np.float32)

    music = lambda self, rng, n: (self.x[:n], self.b)
    steady = lambda self, rng: (self.x, self.b)

    def voice(self, rng, n):
        v = np.cumsum(self.r.standard_normal(n)) * 0.01
        v = v - np.convolve(v, np.ones(400) / 400, "same")  # dull, like an audiobook
        v[n // 2 : n // 2 + SR * 2] = 0
        return v


def test_make():
    rng, bank = np.random.default_rng(2), Fake()
    seen = np.zeros(BEAT + 1)
    for _ in range(300):
        x, y = make(rng, bank)
        assert x.shape == (12 * SR,) and y.shape == (12 * FPS, BEAT + 1) and np.isfinite(x).all() and abs(x).max() <= 1
        assert set(np.unique(y)) <= {IGNORE, 0.0, 1.0}
        gap = slice(12 * FPS // 2 + 5, 12 * FPS // 2 + 45)
        assert (y[gap, :2] <= 0).all()  # nobody speaks there: no voice fault
        seen += (y == 1).any(0)
    assert (seen > 30).all(), seen


def test_fault_names_match_the_package():
    assert tuple(FAULTS) == ear.FAULTS, "add the fault to FAULTS in both training/faults.py and src/wince/ear.py"
    assert set(ear.MESSAGES) == set(ear.FAULTS), "every fault needs a line in MESSAGES in src/wince/ear.py"

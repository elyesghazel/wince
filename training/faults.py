"""Break good audio on purpose, and say exactly what was broken and when.

Every fault has a harmless twin that goes through the same processing (a mix with the
voice on top, a mild EQ, a cut that keeps the beat), so the model can't learn "was edited".
"""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 24000
FPS = 25                      # label frames per second
HOP = SR // FPS
FAULTS = ["buried", "harsh", "offbeat"]
BEAT = len(FAULTS)            # one extra label column: where the beats are, only a training aid
IGNORE = -1.0                 # grey zone: neither right nor wrong

SPEECH_BAND = butter(2, [300, 5000], "bandpass", fs=SR, output="sos")


def rms(x):
    return float(np.sqrt(np.mean(x * x) + 1e-12))


def active(voice):
    """Per-frame speech activity: within 30 dB of the loud parts, gaps under 0.4 s filled."""
    n = len(voice) // HOP
    e = 10 * np.log10(np.mean(voice[: n * HOP].reshape(n, HOP) ** 2, axis=1) + 1e-12)
    on = e > max(np.percentile(e, 95) - 30, -65)
    idx = np.flatnonzero(on)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a <= 0.4 * FPS:
            on[a:b] = True
    return on


def voice_over_music_db(voice, music, on):
    """Voice against music in the band where speech is understood, only while someone speaks."""
    m = np.repeat(on, HOP) & (np.convolve(abs(music[: len(on) * HOP]), np.ones(HOP) / HOP, "same") > 1e-4)
    if m.sum() < SR // 2:
        return 0.0                                                        # they never sound together
    v = sosfilt(SPEECH_BAND, voice)[: len(m)][m]
    b = sosfilt(SPEECH_BAND, music)[: len(m)][m]
    return 20 * np.log10(rms(v) / rms(b))


def peak_sos(f, db, q):
    a = 10 ** (db / 40)
    w = 2 * np.pi * f / SR
    al = np.sin(w) / (2 * q)
    b0, b1, b2 = 1 + al * a, -2 * np.cos(w), 1 - al * a
    a0, a1, a2 = 1 + al / a, -2 * np.cos(w), 1 - al / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1, a1 / a0, a2 / a0]])


def brightness(voice, on):
    """2-6.5 kHz against 100-600 Hz in dB, while someone speaks. Audiobooks sit near -15, well
    produced video voices between -15 and -4, a phone-like or piercing voice above 0."""
    n = min(len(on), len(voice) // HOP)
    f = np.fft.rfftfreq(HOP, 1 / SR)
    p = (np.abs(np.fft.rfft(voice[: n * HOP].reshape(n, HOP)[on[:n]] * np.hanning(HOP))) ** 2).sum(0)
    return 10 * np.log10((p[(f > 2000) & (f < 6500)].sum() + 1e-12) / (p[(f > 100) & (f < 600)].sum() + 1e-12))


def eq(x, rng, strength):
    """A random EQ that thins out the body and lifts 2-6 kHz. Strength 0.2 is a normal mix, 1 hurts."""
    kind = rng.choice(["both", "thin", "shrill"], p=[0.6, 0.2, 0.2])
    y = sosfilt(butter(2, rng.uniform(40, 120), "highpass", fs=SR, output="sos"), x)
    if kind != "shrill":
        y = sosfilt(butter(int(rng.integers(1, 5)), 80 + rng.uniform(300, 700) * strength, "highpass", fs=SR, output="sos"), y)
    if kind != "thin":
        y = sosfilt(peak_sos(rng.uniform(2200, 5500), rng.uniform(8, 17) * strength, rng.uniform(0.5, 1.6)), y)
    return y * rms(x) / rms(y)


def harsh_eq(x, on, rng):
    """Thin or shrill. What counts is how the voice ends up, not how much was turned."""
    for _ in range(8):
        y = eq(x, rng, rng.uniform(0.6, 1.5))
        if 0 <= brightness(y, on) <= 16:
            return y
    return None


def harmless_eq(x, on, rng):
    """The same EQ used with care, or one that is dull or boomy. Never brighter than good video voices."""
    for _ in range(8):
        kind = rng.choice(["bright", "dull", "boomy"], p=[0.7, 0.15, 0.15])
        if kind == "bright":
            y = eq(x, rng, rng.uniform(0.05, 1.0))
        elif kind == "dull":
            y = sosfilt(butter(1, rng.uniform(2500, 7000), "lowpass", fs=SR, output="sos"), x)
        else:
            y = sosfilt(peak_sos(rng.uniform(90, 250), rng.uniform(4, 9), rng.uniform(0.6, 1.2)), x)
        if brightness(y, on) <= -4:
            return y * rms(x) / rms(y)
    return x


def cut(music, beats, n, rng, offbeat):
    """Cut a steady track once. Returns (audio of length n, cut time, beats) or None if it does not fit.

    offbeat: the beat jumps by 20-80 % of a beat. Otherwise a whole number of bars is
    skipped or repeated, so the edit is there but the beat carries on.
    """
    period = float(np.median(np.diff(beats)))
    for _ in range(20):
        start = rng.uniform(0, len(music) / SR - n / SR)
        at = rng.uniform(2.5, n / SR - 2.5)          # seconds into the result
        src = start + at
        i = int(np.argmin(abs(beats - src)))
        bars = int(rng.choice([-2, -1, 1, 2]))
        j = i + 4 * bars
        if not 0 <= j < len(beats) or abs(beats[i] - src) > period:
            continue
        jump = beats[j] - beats[i]
        if abs(jump - 4 * bars * period) > 0.05 * period:
            continue                                  # tempo drifts here
        if offbeat:
            if rng.random() < 0.5:                    # a small bite instead of whole bars
                jump = 0.0
            slip = rng.uniform(0.2, 0.8) * period
            if not 0.09 <= slip <= period - 0.09:
                continue
            jump += slip
        s, a, b = (int(t * SR) for t in (start, src, src + jump))
        fade = int(rng.uniform(0.003, 0.03) * SR)
        if b < 0 or b + n - (a - s) > len(music):
            continue
        r = np.linspace(0, 1, fade)
        seam = music[a : a + fade] * np.sqrt(1 - r) + music[b : b + fade] * np.sqrt(r)
        kept = np.concatenate([beats[(beats >= start) & (beats < src)] - start, beats[beats > src + jump] - jump - start])
        return np.concatenate([music[s:a], seam, music[b + fade :]])[:n], at, kept
    return None


def enter_or_leave(music, y, rng):
    """Music that starts late or stops early, hard or faded. Normal in videos, never a fault."""
    n = len(music)
    t, at, fade = np.arange(n) / SR, rng.uniform(1.5, n / SR - 1.5), rng.choice([0.01, rng.uniform(0.1, 2.0)])
    ramp = np.clip((t - at) / fade, 0, 1)
    if rng.random() < 0.5:
        ramp = 1 - ramp
    y[ramp[: len(y) * HOP : HOP] < 0.1, BEAT] = 0
    return music * ramp


def make(rng, bank, seconds=12.0, scenes=(0.45, 0.1, 0.45)):
    """One training example: (audio, labels[frames, faults + beat])."""
    n = int(seconds * SR)
    frames = n // HOP
    y = np.zeros((frames, BEAT + 1), np.float32)

    scene = rng.choice(["music", "voice", "both"], p=scenes)
    music = voice = None
    if scene != "voice":
        want = rng.choice(["none", "offbeat", "onbeat"], p=[0.3, 0.45, 0.25])
        got = None
        if want != "none":
            track, beats = bank.steady(rng)
            got = cut(track, beats, n, rng, want == "offbeat")
        if got:
            music, at, beats = got
            if want == "offbeat":
                c = int(at * FPS)
                y[max(0, c - 2) : c + 3, 2] = 1
                y[max(0, c - 6) : max(0, c - 2), 2] = IGNORE
                y[c + 3 : c + 7, 2] = IGNORE
        else:
            music, beats = bank.music(rng, n)
        i = np.round(beats * FPS).astype(int)
        i = i[(i >= 0) & (i < frames)]
        for near in (i - 1, i + 1):
            y[near[(near >= 0) & (near < frames)], BEAT] = IGNORE
        y[i, BEAT] = 1
        if not (y[:, 2] == 1).any() and rng.random() < 0.2:
            music = enter_or_leave(music, y, rng)
    if scene != "music":
        voice = bank.voice(rng, n)
        on = active(voice)[:frames]

        bad = harsh_eq(voice, on, rng) if rng.random() < 0.35 else None
        harsh = bad is not None
        part = np.ones(n, bool)
        if harsh and rng.random() < 0.4:                              # only one stretch of it
            a = rng.uniform(0, seconds - 4)
            t = np.arange(n) / SR
            part = (t >= a) & (t < a + rng.uniform(3, seconds - a))
        fine = harmless_eq(voice, on, rng) if rng.random() < 0.8 else voice
        voice = np.where(part, bad, fine) if harsh else fine

        if music is not None:
            ratio = voice_over_music_db(voice, music, on)
            loudest = 14 if (y[:, 2] == 1).any() else 24                  # a cut has to stay audible under the voice
            target = rng.uniform(-12, -2) if rng.random() < 0.4 else rng.uniform(7, loudest)
            gain = np.full(n, 10 ** ((ratio - target) / 20))
            buried = np.full(frames, target < 0)
            if rng.random() < 0.4:                                    # the balance changes halfway
                a = int(rng.uniform(3, seconds - 3) * FPS)
                other = rng.uniform(7, loudest) if target < 0 else rng.uniform(-12, -2)
                k = np.interp(np.arange(n), [a * HOP, (a + 5) * HOP], [0, 1])
                gain = gain ** (1 - k) * (10 ** ((ratio - other) / 20)) ** k
                buried[a:] = other < 0
                y[a : a + 6, 0] = IGNORE
            loud = np.abs(music[: frames * HOP]).reshape(frames, HOP).max(1) > 1e-3
            loud = np.convolve(loud, np.ones(9), "same") > 0                 # no music, nothing to be buried under
            y[:, 0] = np.where(y[:, 0] == IGNORE, IGNORE, buried & on & loud)
            if rng.random() < 0.4:                                        # music comes up while nobody speaks
                up = 10 ** (rng.uniform(2, 12) / 20)
                w = int(rng.uniform(0.1, 0.5) * SR)
                quiet = np.repeat(~on, HOP).astype(float)
                gain = gain * up ** np.convolve(quiet, np.ones(w) / w, "same")
            music = music * gain
        if harsh:
            mask = part[: frames * HOP : HOP] & on
            y[mask, 1] = 1
            if music is not None:                                     # can't judge a voice nobody hears
                y[(y[:, 0] == 1) & mask, 1] = IGNORE

    x = music if voice is None else voice if music is None else voice + music
    if rng.random() < 0.35:                                               # loud masters are squashed
        push = rng.uniform(1, 3) / (np.quantile(abs(x), 0.999) + 1e-9)
        x = np.tanh(x * push)
    x = x / rms(x) * 10 ** (rng.uniform(-28, -14) / 20)
    return (x / max(1.0, float(abs(x).max()))).astype(np.float32), y

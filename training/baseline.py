"""What existing tools can do without our model, on the same clips and with the same false-alarm budget.

buried: Silero VAD finds the speech, Demucs splits voice and music, then compare their level.
offbeat: a beat tracker (beat_this), then the point where the beats before and after disagree most.
harsh: 2-6.5 kHz against 100-600 Hz while someone speaks.
Only asks "is it in this clip", never "where", so it has the easier job.
"""
import sys

import numpy as np
import torch

from evaluate import build, good
from faults import FAULTS, FPS, HOP, SPEECH_BAND, SR, sosfilt


def jump(b, side=6):
    """How far the beat grid moves at its worst point, 0 to 0.5 beats, times how regular both sides are."""
    if len(b) < 8:
        return 0
    turn = np.exp(2j * np.pi * b / np.median(np.diff(b)))
    best = 0
    for i in range(3, len(b) - 2):
        left, right = turn[max(0, i - side) : i].mean(), turn[i : i + side].mean()
        best = max(best, abs(np.angle(left * np.conj(right))) / (2 * np.pi) * abs(left) * abs(right))
    return best


def scores(clips):
    from beat_this.inference import Audio2Beats
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from silero_vad import get_speech_timestamps, load_silero_vad
    import soxr
    vad = load_silero_vad(onnx=True)
    split, find = get_model("htdemucs").cuda().eval(), Audio2Beats(checkpoint_path="final0", device="cuda")
    out = []
    for x, _ in clips:
        with torch.inference_mode():
            up = torch.from_numpy(soxr.resample(x, SR, split.samplerate)).float()
            stems = apply_model(split, up[None, None].repeat(1, 2, 1).cuda(), shifts=0)[0].mean(1).cpu().numpy()
            beats, _ = find(x, SR)
        v = soxr.resample(stems[split.sources.index("vocals")], split.samplerate, SR)
        m = soxr.resample(stems.sum(0), split.samplerate, SR) - v
        n = min(len(v), len(m)) // HOP
        power = lambda s: np.convolve(np.mean(sosfilt(SPEECH_BAND, s)[: n * HOP].reshape(n, HOP) ** 2, axis=1), np.ones(FPS) / FPS, "same")
        # speech has to be found in the separated voice: under loud music the mix alone hides it
        on = np.zeros(n, bool)
        for t in get_speech_timestamps(torch.from_numpy(soxr.resample(v, SR, 16000)).float(), vad, sampling_rate=16000):
            on[int(t["start"] / 16000 * FPS) : int(t["end"] / 16000 * FPS)] = True
        over = 10 * np.log10((power(m)[on] + 1e-10) / (power(v)[on] + 1e-10))
        buried = np.quantile(over, (0.3, 0.5, 0.7, 0.9)) if on.sum() > FPS else [-99] * 4
        f, talk = np.fft.rfftfreq(HOP, 1 / SR), x[: n * HOP].reshape(n, HOP)[on]
        p = (np.abs(np.fft.rfft(talk * np.hanning(HOP))) ** 2).sum(0)
        harsh = p[(f > 2000) & (f < 6500)].sum() / (p[(f > 100) & (f < 600)].sum() + 1e-9) if on.sum() > FPS else 0
        odd = jump(np.asarray(beats))
        out.append([*buried, harsh, odd])
    return np.array(out)


def auc(s, clips, k):
    """How often a broken clip scores higher than a good one: 0.5 is guessing, 1 is perfect."""
    bad, ok = s[[(y[:, k] == 1).any() for _, y in clips]], s[[good(y) for _, y in clips]]
    return ((bad[:, None] > ok[None]) + 0.5 * (bad[:, None] == ok[None])).mean()


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    val, test = build("val", 11, count), build("test", 12, count)
    v, t = scores(val), scores(test)
    best = int(np.argmax([auc(v[:, i], val, 0) for i in range(4)]))        # the kindest way to sum up a clip
    v, t = v[:, [best, 4, 5]], t[:, [best, 4, 5]]
    s = t > np.quantile(v[[good(y) for _, y in val]], 0.985, axis=0)
    ok = np.array([good(y) for _, y in test])
    print(f"good clips flagged: {s[ok].any(1).mean():.1%} of {ok.sum()}")
    for k, name in enumerate(FAULTS):
        bad = np.array([(y[:, k] == 1).any() for _, y in test])
        print(f"{name:8} caught {s[bad, k].mean():.1%} of {bad.sum()}, auc {auc(t[:, k], test, k):.3f}")

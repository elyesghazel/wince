"""Decode, log-mel, windows, events. Everything but the model, which is model/ear.onnx."""

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import av
import numpy as np

SR = 24000
FPS = 25  # probability frames per second
HOP = SR // FPS
WINDOW = 12 * SR
STEP = WINDOW // 2
MELS = 96
N_FFT = 1024
# which faults there are, and in what order, comes with the model: model/limits.json
MESSAGES = {
    "buried": "voice buried under the music",
    "harsh": "voice sounds thin or harsh",
    "offbeat": "cut lands off the beat",
}
MOMENTS = {"offbeat"}  # faults that last a moment. All others are judged over a second, not over one syllable
SILENT = 1e-3  # peak of -60 dBFS
MODEL = Path(__file__).parent / "model"
# before 19, PyAV fails on a tag that is not UTF-8 unless told otherwise; 19 dropped the argument
OPEN = {"metadata_errors": "ignore"} if int(av.__version__.split(".")[0]) < 19 else {}


class ReadError(Exception):
    """The file could not be read as audio."""


@dataclass(frozen=True)
class Fault:
    fault: str
    start: float
    end: float
    confidence: float
    message: str


def decode(path):
    """Mono 24 kHz float32 chunks of at least STEP samples (the last one may be shorter)."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ReadError("not a file" if os.path.exists(path) else "no such file")
    if not os.path.getsize(path):
        raise ReadError("empty file")
    held, size, total = [], 0, 0
    try:
        # "file:" keeps ffmpeg from reading a name such as "a:b.wav" as a protocol
        with av.open("file:" + os.path.abspath(path), **OPEN) as container:
            if not container.streams.audio:
                raise ReadError("no audio stream")
            resampler, shape = None, None
            for packet in container.demux(container.streams.audio[0]):
                try:
                    frames = packet.decode()
                except av.InvalidDataError:  # one broken packet does not make the file unreadable
                    continue
                for frame in frames:
                    now = (frame.format.name, frame.layout.name, frame.sample_rate)
                    out = []
                    if now != shape:  # a resampler is tied to one input shape
                        out = resampler.resample(None) if resampler else []
                        resampler, shape = av.AudioResampler(format="flt", layout="mono", rate=SR), now
                    for r in out + resampler.resample(frame):
                        held.append(r.to_ndarray()[0])
                        size += r.samples
                    if size >= STEP:
                        total += size
                        yield np.nan_to_num(np.concatenate(held), posinf=1, neginf=-1)
                        held, size = [], 0
            for r in resampler.resample(None) if resampler else []:
                held.append(r.to_ndarray()[0])
                size += r.samples
    except (av.FFmpegError, OSError, ValueError) as e:
        raise ReadError(getattr(e, "strerror", None) or str(e)) from e
    if not total + size:
        raise ReadError("no sound in it")
    if size:
        yield np.nan_to_num(np.concatenate(held), posinf=1, neginf=-1)


def mel_bank(lo=30, hi=SR / 2):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(lo), mel(hi), MELS + 2) / 2595) - 1)
    f = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    bank = np.clip(np.minimum(up, down), 0, None)
    return (bank / np.clip(bank.sum(1, keepdims=True), 1e-9, None)).astype(np.float32)


BANK = mel_bank()
HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # periodic, as torch


def log_mel(x):
    """[MELS, len(x) // HOP * 4] at a 10 ms hop, like torch.stft(center=True). The model removes the mean itself."""
    columns = len(x) // HOP * 4
    padded = np.pad(x.astype(np.float32), N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[:: HOP // 4][:columns]
    power = np.abs(np.fft.rfft(frames * HANN)) ** 2
    return np.log10(np.clip(BANK @ power.T.astype(np.float32), 1e-10, None))


def probs(infer, chunks):
    """Fault probabilities [frames, faults] for audio of any length, and its length in samples.

    infer maps one WINDOW of samples to [WINDOW // HOP, faults]. Only about one window plus
    one chunk of audio is held at a time.
    """
    done = []  # (first frame, probabilities) per window
    buf, base, at, n = np.zeros(0, np.float32), 0, 0, 0
    for chunk in chunks:
        buf = np.concatenate([buf, chunk])
        n += len(chunk)
        while n >= at + WINDOW:
            done.append((at // HOP, infer(buf[at - base : at - base + WINDOW])))
            # keep from the window just run: the final window may reach back that far
            buf, base = buf[at - base :].copy(), at
            at += STEP
    buf = np.pad(buf, (0, max(0, WINDOW - n)))
    last = max(0, (n - WINDOW) // HOP * HOP)
    if not done or done[-1][0] != last // HOP:
        done.append((last // HOP, infer(buf[last - base : last - base + WINDOW])))

    size = WINDOW // HOP
    ramp = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1)[:, None] / size  # trust the middle most
    rows = max(n, WINDOW) // HOP
    total, weight = np.zeros((rows, done[0][1].shape[1])), np.zeros((rows, 1))
    for first, p in done:
        total[first : first + size] += p * ramp
        weight[first : first + size] += ramp
    return (total / np.maximum(weight, 1e-9))[: max(1, n // HOP)], n


def smooth(p, names):
    p = p.copy()
    for k, name in enumerate(names):
        if name not in MOMENTS:
            p[:, k] = np.convolve(np.pad(p[:, k], FPS // 2, mode="edge"), np.ones(FPS) / FPS, "valid")
    return p


def events(p, limits):
    """Stretches above the limit. Gaps under half a second are one stretch."""
    found = []
    for k, name in enumerate(limits):
        hot = np.flatnonzero(p[:, k] > limits[name])
        for group in np.split(hot, np.flatnonzero(np.diff(hot) > FPS // 2) + 1) if len(hot) else []:
            found.append(
                Fault(
                    fault=name,
                    start=round(int(group[0]) / FPS, 2),
                    end=round((int(group[-1]) + 1) / FPS, 2),
                    confidence=round(float(p[group, k].max()), 2),
                    message=MESSAGES[name],
                )
            )
    return sorted(found, key=lambda f: f.start)


@lru_cache(maxsize=1)
def _model():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)  # more threads mostly spin: more CPU, no faster
    session = onnxruntime.InferenceSession(str(MODEL / "ear.onnx"), options, providers=["CPUExecutionProvider"])
    return session, json.loads((MODEL / "limits.json").read_text())


def _infer(x):
    session, limits = _model()
    if np.abs(x).max() < SILENT:  # the model never heard silence and would guess
        return np.zeros((WINDOW // HOP, len(limits)))
    return session.run(["probs"], {"mel": log_mel(x)[None]})[0][0]


def hear(path):
    """(duration in seconds, faults). Raises ReadError."""
    peak = 0.0

    def chunks():
        nonlocal peak
        for x in decode(path):
            peak = max(peak, float(np.abs(x).max()))
            yield x

    p, n = probs(_infer, chunks())
    if peak < SILENT:
        raise ReadError("it is silent")
    limits = _model()[1]
    return round(n / SR, 2), events(smooth(p, limits), limits)


def listen(path) -> list[Fault]:
    """What sounds wrong in an audio or video file, and when. Raises ReadError."""
    return hear(path)[1]

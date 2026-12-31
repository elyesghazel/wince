import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wince import Fault, ReadError, ear, listen
from wince.cli import clock, main, span

SR, HOP, W = ear.SR, ear.HOP, ear.WINDOW
NAMES = ("buried", "harsh", "offbeat")


def loud(window):
    """A stand-in model: the value of each frame is the mean level of its samples."""
    return np.abs(window.reshape(-1, HOP)).mean(1)[:, None].repeat(3, 1)


def pieces(x, size):
    return (x[i : i + size] for i in range(0, len(x), size))


LENGTHS = [
    1,
    HOP - 1,
    HOP,
    SR // 2,
    W - 1,
    W,
    W + 1,
    W + HOP,
    W + HOP - 1,
    W * 3 // 2,
    W * 3 // 2 + 1,
    2 * W,
    5 * W + 7,
]


@pytest.mark.parametrize("n", LENGTHS)
def test_windows_cover_every_frame(n):
    x = np.random.default_rng(n).uniform(0.1, 1, n).astype(np.float32)
    p, length = ear.probs(loud, pieces(x, 7001))
    frames = max(1, n // HOP)
    assert length == n and p.shape == (frames, 3)
    # every frame must be exactly what one window saw there, whatever the chunking was
    padded = np.pad(x, (0, max(0, HOP - n % HOP) if n < W else 0))
    want = np.abs(padded[: frames * HOP].reshape(frames, HOP)).mean(1)
    assert np.allclose(p[:, 0], want, atol=1e-6)


def test_window_starts():
    seen = []

    def spy(window):
        seen.append(int(window[0]))
        return np.zeros((W // HOP, 3))

    n = 4 * W + 5 * HOP + 3
    ear.probs(spy, pieces(np.arange(n, dtype=np.float32), 100_000))
    assert seen == [*range(0, n - W + 1, W // 2), (n - W) // HOP * HOP]


def test_smooth():
    p = np.zeros((200, 3))
    p[100] = 1  # one frame: a cut keeps it, a voice is averaged over the second around it
    q = ear.smooth(p, NAMES)
    assert q[100, 2] == 1 and q[99, 2] == 0
    assert np.allclose(q[88:113, :2], 1 / 25) and not q[:88, :2].any() and not q[113:, :2].any()
    assert np.allclose(ear.smooth(np.ones((3, 3)), NAMES), 1)  # shorter than the second


def test_events_merge():
    p = np.zeros((200, 3))
    p[10:20, 0] = 0.95
    p[31:40, 0] = 0.99  # 0.44 s gap: same stretch
    p[60:70, 0] = 0.92  # 0.84 s gap: a new one
    p[5:8, 2] = 0.97
    p[150:160, 1] = 0.9  # not above the limit
    found = ear.events(p, dict.fromkeys(NAMES, 0.9))
    assert [(f.fault, f.start, f.end, f.confidence) for f in found] == [
        ("offbeat", 0.2, 0.32, 0.97),
        ("buried", 0.4, 1.6, 0.99),
        ("buried", 2.4, 2.8, 0.92),
    ]


def reference_signal():
    t = np.arange(SR) / SR
    return (
        0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t) + 0.05 * np.sin(2 * np.pi * 7000 * t * t)
    ).astype(np.float32)


# (band, column): value, computed once with torch.stft and the mel bank in training/model.py
REFERENCE = {
    (2, 0): 0.4108,
    (2, 17): -4.4,
    (2, 50): -4.8226,
    (2, 99): 0.9859,
    (14, 0): 3.0321,
    (14, 17): 3.6196,
    (14, 50): 3.6196,
    (14, 99): 3.5078,
    (30, 0): -0.3334,
    (30, 99): -0.7708,
    (48, 0): -0.6015,
    (48, 17): 1.3752,
    (48, 99): -1.524,
    (61, 0): -0.6095,
    (61, 99): -1.4112,
    (75, 0): -1.7822,
    (75, 99): -2.7737,
    (88, 0): -2.3401,
    (88, 99): -2.0065,
}


def test_log_mel_stored():
    m = ear.log_mel(reference_signal())
    assert m.shape == (96, 100)
    for (band, column), value in REFERENCE.items():
        assert m[band, column] == pytest.approx(value, abs=1e-3), (band, column)


def test_log_mel_torch():
    torch = pytest.importorskip("torch")
    from model import Ear

    net, x = Ear(), reference_signal()
    s = torch.stft(torch.from_numpy(x), 1024, HOP // 4, window=net.window, return_complex=True).abs().square()
    want = (net.bank @ s[:, : len(x) // HOP * 4]).clamp(min=1e-10).log10().numpy()
    assert np.allclose(ear.BANK, net.bank.numpy(), atol=1e-7)
    got = ear.log_mel(x)
    audible = want > -6  # below that only float32 rounding is left
    assert np.abs(got - want)[audible].max() < 1e-3


def test_shipped_model():
    session, limits = ear._model()
    out = session.run(["probs"], {"mel": np.zeros((2, 96, 1200), np.float32)})[0]
    assert out.shape == (2, 300, 3) and (out >= 0).all() and (out <= 1).all()
    assert len(limits) == 3 and set(limits) <= set(ear.MESSAGES), "every fault needs a sentence in MESSAGES"


@pytest.mark.parametrize(
    "name,rate,layout,video",
    [
        ("a.wav", 8000, "mono", False),
        ("a.wav", 44100, "stereo", False),
        ("a.wav", 48000, "5.1", False),
        ("a.wav", 192000, "mono", False),
        ("a.mp3", 22050, "mono", False),
        ("a.mp3", 44100, "stereo", False),
        ("a.mp4", 48000, "stereo", False),
        ("v.mp4", 44100, "mono", True),
    ],
)
def test_decode(write, tone, name, rate, layout, video):
    path = write(name, tone(2, rate), rate, layout, video)
    x = np.concatenate(list(ear.decode(path)))
    assert x.dtype == np.float32 and abs(len(x) / SR - 2) < 0.15
    assert abs(np.argmax(np.abs(np.fft.rfft(x))) / (len(x) / SR) - 440) < 2  # same pitch: the rate was converted
    assert listen(path) is not None


@pytest.mark.parametrize("seconds", [0.001, 0.02, 0.5])
def test_short(write, tone, seconds):
    assert isinstance(listen(write("s.wav", tone(seconds))), list)


def test_silence(write):
    with pytest.raises(ReadError, match="silent"):  # a render without sound is no good mix
        listen(write("q.wav", np.zeros(30 * SR, np.float32)))


def test_name_with_colon(write, tone):
    assert np.concatenate(list(ear.decode(write("take:2.wav", tone(1))))).size == SR


def test_unreadable(tmp_path, write, tone):
    (tmp_path / "empty.wav").write_bytes(b"")
    (tmp_path / "junk.mp4").write_bytes(b"not a video" * 100)
    write("nothing.wav", tone(0))
    for name in ("empty.wav", "junk.mp4", "nothing.wav", "missing.wav", "."):
        with pytest.raises(ReadError):
            listen(tmp_path / name)


def test_video_without_audio(tmp_path):
    import av

    with av.open(str(tmp_path / "mute.mp4"), "w") as out:
        stream = out.add_stream("mpeg4", rate=5)
        stream.width = stream.height = 64
        out.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "rgb24")))
        out.mux(stream.encode(None))
    with pytest.raises(ReadError, match="no audio"):
        listen(tmp_path / "mute.mp4")


def test_clock():
    assert clock(7.2) == "0:07.2" and clock(59.96) == "1:00.0" and clock(3725.04) == "62:05.0"
    assert (
        span(Fault("offbeat", 19.36, 19.44, 1, "")) == "0:19.4"
        and span(Fault("buried", 1, 2, 1, "")) == "0:01.0-0:02.0"
    )


@pytest.fixture
def heard(monkeypatch):
    """Make the model hear a bad cut from 1 s to 2 s."""

    def infer(window):
        p = np.zeros((W // HOP, 3))
        p[25:50, 2] = 0.97
        return p

    monkeypatch.setattr(ear, "_infer", infer)


EXAMPLES = Path(__file__).parents[1] / "examples"


def test_examples(capsys):
    assert main([str(EXAMPLES / "clean.mp3")]) == 0
    assert capsys.readouterr().out == "nothing wrong heard\n"
    found = listen(EXAMPLES / "broken.mp3")
    made = {"buried": (5.2, 9.4), "harsh": (10, 14), "offbeat": (19.0, 19.4)}  # examples/README.md
    assert [f.fault for f in found] == list(made)
    assert all(f.start < made[f.fault][1] and f.end > made[f.fault][0] for f in found)


def test_cli_odd_name(heard, write, tone):
    """A name that is not valid text must not look like a finding, and a closed pipe is no traceback."""
    path = os.fsencode(write("a.wav", tone(1)))
    odd = os.path.join(os.path.dirname(path), b"bad\xff.wav")
    os.rename(path, odd)
    r = subprocess.run([sys.executable, "-m", "wince.cli", odd, b"missing.wav"], capture_output=True)
    assert r.returncode == 2 and rb"bad\udcff.wav" in r.stdout and b"Traceback" not in r.stderr


def test_cli_faults(write, tone, heard, capsys):
    path = str(write("a.wav", tone(3)))
    assert main([path]) == 1
    assert capsys.readouterr().out == "0:01.0-0:02.0  cut lands off the beat  97%\n"
    assert main(["--json", path]) == 1
    assert json.loads(capsys.readouterr().out) == [
        {
            "file": path,
            "duration": 3.0,
            "faults": [
                {
                    "fault": "offbeat",
                    "start": 1.0,
                    "end": 2.0,
                    "confidence": 0.97,
                    "message": "cut lands off the beat",
                }
            ],
        }
    ]
    assert listen(path) == [Fault("offbeat", 1.0, 2.0, 0.97, "cut lands off the beat")]


def test_cli_unreadable(write, tone, heard, capsys):
    path = str(write("a.wav", tone(3)))
    assert main(["--json", "missing.wav", path]) == 2
    out, err = capsys.readouterr()
    assert err == "wince: missing.wav: no such file\n"
    assert json.loads(out)[0] == {"file": "missing.wav", "error": "no such file"}
    assert len(json.loads(out)[1]["faults"]) == 1


def test_broken_tag(write, tone):
    """Old recorders write Latin-1 tags. That must not make a file unreadable."""
    path = write("tag.wav", tone(1))
    info = b"INFOINAM\x06\x00\x00\x00Z\xfcrich"
    data = path.read_bytes() + b"LIST" + len(info).to_bytes(4, "little") + info
    path.write_bytes(data[:4] + (len(data) - 8).to_bytes(4, "little") + data[8:])
    assert listen(path) is not None


def test_mcp_answers_with_the_reason():
    from wince.mcp import listen as tool

    assert tool("~/missing.wav") == {"file": os.path.expanduser("~/missing.wav"), "error": "no such file"}
    assert [f["fault"] for f in tool(str(EXAMPLES / "broken.mp3"))["faults"]] == ["buried", "harsh", "offbeat"]


def test_registry_entry_matches_the_package():
    from wince import __version__

    root = Path(__file__).parent.parent
    entry = json.loads((root / "server.json").read_text())
    assert entry["version"] == entry["packages"][0]["version"] == __version__
    assert f"<!-- mcp-name: {entry['name']} -->" in (root / "README.md").read_text()

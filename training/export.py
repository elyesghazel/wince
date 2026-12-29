"""python training/export.py <ear.pt> <limits.json> [--weights] : write src/wince/model/ and check it against torch.

--weights also writes dist/ear.pt, the torch weights to attach to a release (for train.py --start).
The ONNX takes `mel` [batch, 96, 1200], the log-mel BEFORE mean subtraction, and returns `probs` [batch, 300, 3].
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from faults import FAULTS
from model import Ear
from wince import ear

OUT = ear.MODEL


class FromMel(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, mel):
        return self.net.from_mel(mel)[..., : len(FAULTS)].sigmoid()


def check_clips():
    rng = np.random.default_rng(0)
    t = np.arange(ear.WINDOW) / ear.SR
    noise = 0.1 * rng.standard_normal(ear.WINDOW)
    tones = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3000 * t)
    # -80 dB of noise: between the lines of a pure tone only float32 rounding is left, where torch differs from itself
    tones = tones + 1e-4 * rng.standard_normal(ear.WINDOW)
    return [noise.astype(np.float32), tones.astype(np.float32)]


def main(checkpoint, limits_file, weights=None):
    limits = json.loads(Path(limits_file).read_text())
    limits = {name: float(limits[name]) for name in FAULTS}
    missing = set(FAULTS) - set(ear.MESSAGES)
    assert not missing, f"add a sentence for {missing} to MESSAGES in src/wince/ear.py"
    net = Ear()
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.eval()
    if weights:
        assert weights == "--weights", f"unknown argument {weights}"
        Path("dist").mkdir(exist_ok=True)
        torch.save(net.state_dict(), "dist/ear.pt")
    torch.backends.mha.set_fastpath_enabled(False)  # the fused attention op has no ONNX form

    # nothing in the package changes unless the check passes
    with tempfile.TemporaryDirectory() as tmp:
        onnx_file = Path(tmp) / "ear.onnx"
        torch.onnx.export(
            FromMel(net).eval(),
            torch.zeros(1, ear.MELS, ear.WINDOW // ear.HOP * 4),
            str(onnx_file),
            input_names=["mel"],
            output_names=["probs"],
            dynamic_axes={"mel": {0: "batch"}, "probs": {0: "batch"}},
            opset_version=17,
            do_constant_folding=False,  # else every index table is written out, 5 MB of them
            dynamo=False,
        )
        session = onnxruntime.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        clips = check_clips()
        with torch.inference_mode():
            want = net(torch.from_numpy(np.stack(clips)))[..., : len(FAULTS)].sigmoid().numpy()
        got = session.run(["probs"], {"mel": np.stack([ear.log_mel(x) for x in clips])})[0]
        worst = float(np.abs(want - got).max())
        assert got.shape == (len(clips), ear.WINDOW // ear.HOP, len(FAULTS)), got.shape
        assert worst < 1e-3, f"torch and onnx differ by {worst}"
        OUT.mkdir(exist_ok=True)
        shutil.copy(onnx_file, OUT / "ear.onnx")
    (OUT / "limits.json").write_text(json.dumps(limits) + "\n")
    print(f"wrote {OUT}: ear.onnx {(OUT / 'ear.onnx').stat().st_size / 1e6:.1f} MB, worst difference {worst:.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:])

"""The six public clips Gemini 4 Neon was tested on. Only scored, never trained or tuned on.
https://github.com/cognitive-unload/gemini-neon-hearing (round 3, one clip at a time, no clean copy to compare with)
"""
import json, sys

import torch

from torch_ear import events, load, probs
from faults import FAULTS
from model import Ear
from train import DATA

NAME = {"vocal_buried": "buried", "harsh_thin_eq": "harsh", "rhythm_or_splice_glitch": "offbeat"}

if __name__ == "__main__":
    run = DATA / "runs" / sys.argv[1]
    net = Ear().eval()
    net.load_state_dict(torch.load(run / "ear.pt", map_location="cpu", weights_only=True))
    limits = json.loads((run / "limits.json").read_text())
    truth = json.loads((DATA / "exam/ground_truth.json").read_text())
    pairs = next(v for v in [truth, *truth.values()] if isinstance(v, dict) and "r3_p1" in v)
    for p in ("r3_p1", "r3_p2", "r3_p3"):
        for side in ("clean_file", "flawed_file"):
            q = probs(net, load(DATA / "exam/wavs" / pairs[p][side]))
            found = [f"{e['fault']} {e['start']}-{e['end']}" for e in events(q, limits)]
            want = NAME[pairs[p]["flaw_category"]] if side == "flawed_file" else "clean"
            right = (not found) if want == "clean" else any(f.startswith(want) for f in found)
            print("ok   " if right else "WRONG", pairs[p][side], "should be", want, "-", found or "nothing", dict(zip(FAULTS, q.max(0).round(2))))

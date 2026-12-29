"""False alarms on finished, published audio: python training/false_alarms.py <run> <folder of files>"""
import json, sys
from pathlib import Path

import torch

from torch_ear import events, load, probs
from faults import FAULTS, SR
from model import Ear
from train import DATA

run = DATA / "runs" / sys.argv[1]
net = Ear().cuda().eval()
net.load_state_dict(torch.load(run / "ear.pt", weights_only=True))
limits, minutes, total = json.loads((run / "limits.json").read_text()), 0, 0
for f in sorted(Path(sys.argv[2]).expanduser().glob("*.wav")):
    x = load(f)
    p = probs(net, x)
    found = events(p, limits)
    minutes, total = minutes + len(x) / SR / 60, total + len(found)
    print(f"{f.stem:9} {len(x) / SR:5.0f}s max {dict(zip(FAULTS, p.max(0).round(2).tolist()))}", *[f"{e['fault']} {e['start']}-{e['end']}" for e in found][:12], sep="  ")
print(f"{total} findings in {minutes:.0f} minutes")

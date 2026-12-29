"""Pass or stop: 8 of 10 broken clips caught per fault, at most 1 in 20 good clips flagged, on unheard songs and voices."""
import json, sys

import numpy as np
import torch

from torch_ear import events, probs
from faults import FAULTS, FPS, IGNORE, make
from model import Ear
from train import DATA, Bank


def build(split, seed, count):
    rng, bank = np.random.default_rng(seed), Bank(split)
    return [(x, y[:, : len(FAULTS)]) for x, y in (make(rng, bank) for _ in range(count))]


def hit(found, y, k):
    """The right fault at the right place: cuts within 0.25 s, stretches must overlap."""
    t = np.flatnonzero(y[:, k] == 1) / FPS
    slack = 0.25 if FAULTS[k] == "offbeat" else 0
    return any(e["fault"] == FAULTS[k] and e["end"] + slack >= t[0] and e["start"] - slack <= t[-1] for e in found)


def good(y):
    return (y == 0).all()


if __name__ == "__main__":
    run = DATA / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "first")
    net = Ear().cuda().eval()
    net.load_state_dict(torch.load(run / "ear.pt", weights_only=True))

    val = [(probs(net, x), y) for x, y in build("val", 11, 3000)]
    limits = {}
    for k, name in enumerate(FAULTS):          # 1.5 % false alarms per fault, so under 5 % together, and never less than "more likely than not"
        limits[name] = max(0.5, float(np.quantile([p[:, k].max() for p, y in val if good(y)], 0.985)))
    (run / "limits.json").write_text(json.dumps(limits))

    test, top = [], []
    for x, y in build("test", 12, 3000):
        p = probs(net, x)
        test.append((events(p, limits), y))
        top.append(p.max(0))
    top = np.array(top)
    clean = [f for f, y in test if good(y)]
    wrong = sum(bool(f) for f in clean) / len(clean)
    print("limits", {k: round(v, 3) for k, v in limits.items()})
    print(f"good clips flagged: {wrong:.1%} of {len(clean)}")
    ok = wrong <= 0.05
    for k, name in enumerate(FAULTS):
        bad = [(f, y) for f, y in test if (y[:, k] == 1).any()]
        r = np.mean([hit(f, y, k) for f, y in bad])
        near = [f for f, y in test if (y[:, k] == 0).all() and not good(y)]
        b, g = top[[(y[:, k] == 1).any() for _, y in test], k], top[[good(y) for _, y in test], k]
        print(f"{name:8} caught {r:.1%} of {len(bad)}, auc {(b[:, None] > g[None]).mean():.3f}, wrongly named in {np.mean([any(e['fault'] == name for e in f) for f in near]):.1%} of clips with another fault")
        ok &= r >= 0.8
    print("PASS" if ok else "FAIL")

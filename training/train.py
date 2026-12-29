import argparse, copy, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from faults import BEAT, FAULTS, IGNORE, SR, make
from model import Ear

DATA = Path(os.environ.get("WINCE_DATA", "~/work/wince")).expanduser()


class Bank:
    """Source audio of one split. Memory-mapped, so 16 workers share it."""

    def __init__(self, split):
        self.m = np.memmap(DATA / "music.i16", np.int16, "r")
        self.s = np.memmap(DATA / "speech.i16", np.int16, "r")
        self.tracks = [t for t in json.loads((DATA / "music.json").read_text()) if t["split"] == split]
        self.beat = [t for t in self.tracks if t["steady"]]
        self.talk = [t for t in json.loads((DATA / "speech.json").read_text()) if t["split"] == split]

    def _song(self, rng, t):
        """A song and its beats, half the time up to 10 % faster or slower: more tempos from the same songs."""
        x, beats = self._get(self.m, t), np.array(t["beats"])
        if rng.random() < 0.5:
            rate = rng.uniform(0.9, 1.1)
            x = np.interp(np.arange(0, len(x) - 1, rate), np.arange(len(x)), x).astype(np.float32)
            beats = beats / rate
        return x, beats

    def _get(self, flat, t):
        return flat[t["at"] : t["at"] + t["n"]].astype(np.float32) / 32768

    def music(self, rng, n):
        while True:
            x, beats = self._song(rng, self.tracks[rng.integers(len(self.tracks))])
            a = rng.integers(len(x) - n + 1)
            x = x[a : a + n]
            if np.sqrt(np.mean(x * x)) > 0.005:
                return x, beats - a / SR

    def steady(self, rng):
        return self._song(rng, self.beat[rng.integers(len(self.beat))])

    def voice(self, rng, n):
        """Neighbouring sentences of one speaker with natural pauses."""
        i = int(rng.integers(len(self.talk)))
        who, out, have = self.talk[i]["speaker"], [np.zeros(int(rng.uniform(0, 1.0) * SR), np.float32)], 0
        while have < n:
            t = self.talk[i % len(self.talk)]
            if t["speaker"] != who:
                i -= int(rng.integers(5, 15))
                who = self.talk[i]["speaker"]
                continue
            out += [self._get(self.s, t), np.zeros(int(rng.uniform(0.1, 1.2) * SR), np.float32)]
            have = sum(map(len, out))
            i += 1
        return np.concatenate(out)[:n]


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, split, seed, scenes=(0.45, 0.1, 0.45)):
        self.split, self.seed, self.scenes = split, seed, scenes

    def __iter__(self):
        w = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, w.id if w else 0])
        bank = Bank(self.split)
        while True:
            yield make(rng, bank, scenes=self.scenes)


def loader(split, seed, batch, workers, **more):
    return iter(torch.utils.data.DataLoader(Stream(split, seed, **more), batch, num_workers=workers, pin_memory=True, prefetch_factor=4))


WEIGHT = {"buried": 1.0, "harsh": 1.0, "offbeat": 8.0}    # a cut is only 5 frames long, so each one counts more


def loss_fn(logits, y):
    keep = (y != IGNORE).float()
    weight = torch.where(y == 1, torch.tensor([*map(WEIGHT.get, FAULTS), 5.0], device=y.device), 1.0)
    return (F.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none") * keep * weight).sum() / keep.sum()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--name", default="first")
    p.add_argument("--rhythm", action="store_true", help="mostly music: learn beats and cuts, the hard part, first")
    p.add_argument("--start", help="continue from these weights instead of from zero")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    net = Ear().cuda()
    if a.start:
        net.load_state_dict(torch.load(a.start, weights_only=True))
    print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.2f} M weights", flush=True)
    slow = copy.deepcopy(net).eval()                         # running average of the weights: this is what gets tested and saved
    pairs = [(s, q) for s, q in zip([*slow.parameters(), *slow.buffers()], [*net.parameters(), *net.buffers()]) if s.is_floating_point()]
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps, pct_start=0.05)
    data, val = loader("train", 1, a.batch, 13, **({"scenes": (0.94, 0.02, 0.04)} if a.rhythm else {})), loader("val", 2, a.batch, 1)
    held = [next(val) for _ in range(12)]
    out = DATA / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        x, y = (t.cuda(non_blocking=True) for t in next(data))
        with torch.autocast("cuda", torch.bfloat16):
            z = net(x)
        loss = loss_fn(z.float(), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_([s for s, _ in pairs], [q for _, q in pairs], 1 / min(step + 1, 1000))
        run += loss.item()
        if step % 500 == 0:
            with torch.no_grad():
                zs = torch.cat([slow(x.cuda()) for x, _ in held]).float()
                ys = torch.cat([y for _, y in held]).cuda()
                v = loss_fn(zs, ys).item()
                r = []
                for k in range(len(FAULTS)):                  # clip level: is the loudest frame right?
                    top = zs[..., k].sigmoid().amax(1)
                    bad, good = top[(ys[..., k] == 1).any(1)], top[(ys[..., k] == 0).all(1)]
                    r.append(f"{FAULTS[k]} {(bad[:, None] > good[None]).float().mean():.3f}")
            beat = zs[..., BEAT].sigmoid()
            r.append(f"beat {beat[ys[..., BEAT] == 1].mean() - beat[ys[..., BEAT] == 0].mean():.2f}")
            print(f"{step} train {run / 500:.4f} val {v:.4f} auc {' '.join(r)}  {time.time() - t0:.0f}s "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
            run = 0.0
            torch.save(slow.state_dict(), out / "ear.pt")

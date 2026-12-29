"""The torch model on the same decoding and windows as the shipped package, for the test scripts."""

import numpy as np
import torch

from faults import FAULTS
from wince import ear


def load(path):
    return np.concatenate(list(ear.decode(path)))


@torch.inference_mode()
def probs(net, x):
    dev = next(net.parameters()).device

    def infer(window):
        return net(torch.tensor(window[None], device=dev))[0, :, : len(FAULTS)].sigmoid().float().cpu().numpy()

    return ear.smooth(ear.probs(infer, [x])[0], FAULTS)


def events(p, limits):
    return [dict(fault=f.fault, start=f.start, end=f.end, sure=f.confidence) for f in ear.events(p, limits)]

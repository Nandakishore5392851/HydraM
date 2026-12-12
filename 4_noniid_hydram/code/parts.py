"""ResNet20-GN cut at any of three depths, built from the same blocks as models.py.

units = [stem, 3 x layer1 block, 3 x layer2 block, 3 x layer3 block, head]   (11 units)
cut name -> number of units on the client:
    stem   -> 1   client = conv1+gn1+relu            smashed data 16x32x32 (tiny client, ~0.5k params)
    layer1 -> 4   client = stem + layer1             smashed data 16x32x32 (the cut used in the IID SplitFed runs)
    layer2 -> 7   client = stem + layer1 + layer2    smashed data 32x16x16 (client holds ~2/3 of the parameters)
Client and server are nn.Sequential, so Hydra-style heads can be sliced off the end of the server.
"""
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from models import _BasicBlockGN, _gn

CUTS = {"stem": 1, "layer1": 4, "layer2": 7}


class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = _gn(16)

    def forward(self, x):
        return F.relu(self.gn1(self.conv1(x)))


class Head(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


def make_units(num_classes=10):
    u = [Stem()]
    u += [_BasicBlockGN(16, 16, 1) for _ in range(3)]
    u += [_BasicBlockGN(16, 32, 2)] + [_BasicBlockGN(32, 32, 1) for _ in range(2)]
    u += [_BasicBlockGN(32, 64, 2)] + [_BasicBlockGN(64, 64, 1) for _ in range(2)]
    u.append(Head(num_classes))
    return u


def make_split(cut="layer1", num_classes=10):
    """Returns (client, server), both nn.Sequential, freshly initialised."""
    c = CUTS[cut]
    u = make_units(num_classes)
    return nn.Sequential(*u[:c]), nn.Sequential(*u[c:])


def label_groups(label_lists, num_groups):
    """Hydra-style grouping, done once: clients ordered by (dominant label, -size) and cut into num_groups
    contiguous chunks of near-equal size, so clients in a group have similar label distributions.
    label_lists: list of 1-D integer tensors/arrays (one per client). Returns {client: group}."""
    dom, size = [], []
    for y in label_lists:
        y = np.asarray(y.cpu() if hasattr(y, "cpu") else y)
        cnt = np.bincount(y, minlength=10)
        dom.append(int(cnt.argmax())); size.append(len(y))
    order = sorted(range(len(label_lists)), key=lambda k: (dom[k], -size[k]))
    out = {}
    for g, chunk in enumerate(np.array_split(np.array(order), num_groups)):
        for k in chunk.tolist():
            out[k] = g
    return out

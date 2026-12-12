"""CIFAR-10 data pipeline: all data lives on the compute device, augmentation is done on-device
(random crop pad 4 + horizontal flip, same as the original PIL pipeline), 5k validation split,
IID or Dirichlet client partitions. No torchvision dependency (reads cifar-10-batches-py directly)."""
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.247, 0.243, 0.261]).view(1, 3, 1, 1)
VAL_SPLIT_SEED = 1234  # fixed: the same 5k validation images for every run and seed


def load_cifar_arrays(data_dir):
    root = None
    for c in (os.path.join(data_dir, "cifar-10-batches-py"), data_dir):
        if os.path.exists(os.path.join(c, "data_batch_1")):
            root = c
            break
    if root is None:
        raise FileNotFoundError(f"cifar-10-batches-py not found under {data_dir}")
    xs, ys = [], []
    for i in range(1, 6):
        with open(os.path.join(root, f"data_batch_{i}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"]); ys += d[b"labels"]
    with open(os.path.join(root, "test_batch"), "rb") as f:
        t = pickle.load(f, encoding="bytes")
    xtr = np.concatenate(xs).reshape(-1, 3, 32, 32).astype(np.uint8)
    xte = t[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8)
    return xtr, np.array(ys, dtype=np.int64), xte, np.array(t[b"labels"], dtype=np.int64)


def synthetic_arrays(n_train=1200, n_test=300, seed=0):
    r = np.random.RandomState(seed)
    return (r.randint(0, 256, (n_train, 3, 32, 32)).astype(np.uint8), r.randint(0, 10, n_train).astype(np.int64),
            r.randint(0, 256, (n_test, 3, 32, 32)).astype(np.uint8), r.randint(0, 10, n_test).astype(np.int64))


def partition(labels, num_clients, alpha, seed, min_size=10):
    """alpha in (None, 0) -> IID equal random chunks; otherwise Dirichlet(alpha) label skew."""
    rng = np.random.RandomState(seed)
    n = len(labels)
    if not alpha:
        return [a for a in np.array_split(rng.permutation(n), num_clients)]
    for _ in range(200):
        parts = [[] for _ in range(num_clients)]
        for c in np.unique(labels):
            idx = rng.permutation(np.where(labels == c)[0])
            p = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx, cuts)):
                parts[k] += part.tolist()
        if min(len(p) for p in parts) >= min_size:
            return [np.array(p) for p in parts]
    raise RuntimeError("could not build Dirichlet partition with min_size")


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def augment(x):
    """x: float [0,1], (B,3,32,32). Random crop (zero pad 4) + horizontal flip, per sample, on device."""
    B, dev = x.shape[0], x.device
    xp = F.pad(x, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (B,), device=dev); ox = torch.randint(0, 9, (B,), device=dev)
    ar = torch.arange(32, device=dev)
    iy = (oy[:, None] + ar)[:, None, :, None]
    ix = (ox[:, None] + ar)[:, None, None, :]
    out = xp[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None], iy, ix]
    flip = torch.rand(B, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


class FedData:
    def __init__(self, device, num_clients, alpha=0.0, seed=42, val_size=5000, data_dir="data",
                 synthetic=False):
        xtr, ytr, xte, yte = synthetic_arrays() if synthetic else load_cifar_arrays(data_dir)
        perm = np.random.RandomState(VAL_SPLIT_SEED).permutation(len(xtr))
        vs = min(val_size, len(xtr) // 5)
        vi, ti = perm[:vs], perm[vs:]
        self.device = device
        f = lambda a: torch.from_numpy(a).float().div(255.0).to(device)
        self.val_x, self.val_y = normalize(f(xtr[vi])), torch.from_numpy(ytr[vi]).to(device)
        self.test_x, self.test_y = normalize(f(xte)), torch.from_numpy(yte).to(device)
        xt, yt = xtr[ti], ytr[ti]
        self.parts = partition(yt, num_clients, alpha, seed)  # partition depends on run seed
        self.cx = [f(xt[p]) for p in self.parts]
        self.cy = [torch.from_numpy(yt[p]).to(device) for p in self.parts]
        self.sizes = [len(p) for p in self.parts]
        self.num_clients = num_clients

    def batch(self, k, idx, aug=True):
        x = self.cx[k][idx]
        if aug:
            x = augment(x)
        return normalize(x), self.cy[k][idx]


def epoch_batches(n, bs, gen):
    """List of index tensors for one epoch; drop_last; clients smaller than bs use one full batch."""
    bs_eff = min(bs, n)
    nb = max(n // bs_eff, 1)
    perm = torch.randperm(n, generator=gen)
    return [perm[i * bs_eff:(i + 1) * bs_eff] for i in range(nb)]

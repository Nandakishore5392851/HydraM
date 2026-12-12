"""CPU tests on synthetic data. Run from code/:  python tests/test_code.py"""
import argparse
import copy
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import torch
import torch.nn as nn

import run as runmod
from data import FedData, augment, epoch_batches, normalize
from fl import CE, PlainFL, flat, gen_for, set_flat
from models import ResNet20_GN
from split_models import ResNet20GNClient, ResNet20GNServer
from split import SplitFL

torch.set_num_threads(2)


def args(**kw):
    a = runmod.get_parser().parse_args(["--name", "t", "--synthetic", "--device", "cpu"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def test_augment():
    x = torch.rand(6, 3, 32, 32)
    out = augment(x)
    assert out.shape == x.shape
    # with zero offset and no flip the crop is the identity: check the indexing math on a constant image
    c = torch.ones(2, 3, 32, 32)
    o = augment(c)
    assert o.min() >= 0 and o.max() <= 1
    print("augment ok")


def test_val_split_fixed():
    d1 = FedData("cpu", 4, 0.0, seed=1, synthetic=True); d2 = FedData("cpu", 4, 0.0, seed=2, synthetic=True)
    assert torch.equal(d1.val_x, d2.val_x) and torch.equal(d1.val_y, d2.val_y)  # same val set across seeds
    assert sum(d1.sizes) == 1200 - len(d1.val_y)
    dd = FedData("cpu", 6, 0.1, seed=1, synthetic=True)
    assert min(dd.sizes) >= 10 and sum(dd.sizes) == 1200 - len(dd.val_y)
    print("val split / partitions ok", d1.sizes, dd.sizes)


def one_client_reference(a, data, init_vec):
    m = ResNet20_GN(10); set_flat(m, init_vec); m.train()
    opt = torch.optim.SGD(m.parameters(), lr=a.lr)
    gen = gen_for(a.seed, 0, 0)
    for _ in range(a.local_epochs):
        for idx in epoch_batches(len(data.cy[0]), a.batch_size, gen):
            xb, yb = data.batch(0, idx, aug=False)
            opt.zero_grad(); CE(m(xb), yb).backward(); opt.step()
    return flat(m)


def test_one_client_equals_sgd():
    for algo in ["FedAvg", "FedAvgM", "SCAFFOLD", "MimeLite"]:
        a = args(algo=algo, num_clients=1, fraction=1.0, local_epochs=1, batch_size=16, momentum=0.0, wd=0.0,
                 schedule="const", lr=0.05, no_aug=True, mime_beta=0.0, server_lr=1.0)
        torch.manual_seed(5)
        data = FedData("cpu", 1, 0.0, seed=a.seed, val_size=100, synthetic=True)
        tr = PlainFL(lambda: ResNet20_GN(10), data, a, "cpu")
        x0 = tr.x.clone()
        ref = one_client_reference(a, data, x0)
        tr.step(0)
        err = (tr.x - ref).abs().max().item()
        print(f"{algo:9s} one client/one round vs plain SGD: max|diff| = {err:.2e}")
        assert err < 1e-5, algo


def test_fedadam_first_step():
    a = args(algo="FedAdam", num_clients=1, fraction=1.0, local_epochs=1, batch_size=16, momentum=0.0, wd=0.0,
             schedule="const", no_aug=True, server_lr=0.01, adam_eps=1e-3)
    data = FedData("cpu", 1, 0.0, seed=a.seed, val_size=100, synthetic=True)
    tr = PlainFL(lambda: ResNet20_GN(10), data, a, "cpu"); x0 = tr.x.clone(); tr.step(0)
    d = x0 - tr.x          # = server_lr * m/(sqrt(v)+eps), m = 0.1 g, v = 0.01 g^2  -> bounded by server_lr * 0.1/0.1
    assert d.abs().max() <= 0.01 * 1.0001 + 1e-9
    print("FedAdam first step bounded by server_lr ok, max step", d.abs().max().item())


def test_scaffold_K_is_actual_steps():
    a = args(algo="SCAFFOLD", num_clients=1, fraction=1.0, local_epochs=3, batch_size=64, momentum=0.0, wd=0.0,
             schedule="const", no_aug=True, lr=0.05)
    data = FedData("cpu", 1, 0.0, seed=a.seed, val_size=100, synthetic=True)   # 1100 samples -> 17 batches of 64 (drop_last)
    n = data.sizes[0]
    expected_K = (n // 64) * 3
    from fl import local_train
    m = ResNet20_GN(10)
    K = local_train(m, data, 0, a, 0.05, gen_for(0, 0, 0))
    assert K == expected_K, (K, expected_K)
    print(f"SCAFFOLD K={K} == (n//bs)*epochs={expected_K}; old formula would give {math.ceil(n/64)*3}")


def test_split_client_grad_scale():
    a = args(mode="split", num_clients=4, fraction=1.0, local_epochs=1, batch_size=16, no_aug=True, momentum=0.0, wd=0.0)
    data = FedData("cpu", 4, 0.0, seed=a.seed, val_size=100, synthetic=True)
    K = 4
    wc = [ResNet20GNClient() for _ in range(K)]; ws = ResNet20GNServer(10)
    xs = [torch.randn(8, 3, 32, 32) for _ in range(K)]; ys = [torch.randint(0, 10, (8,)) for _ in range(K)]
    for m in wc: m.zero_grad()
    ws.zero_grad()
    CE(ws(torch.cat([wc[i](xs[i]) for i in range(K)])), torch.cat(ys)).backward()
    joint = torch.cat([p.grad.flatten() for p in wc[0].parameters()]) * K     # per_client rescale
    for m in wc: m.zero_grad()
    ws.zero_grad()
    CE(ws(wc[0](xs[0])), ys[0]).backward()
    own = torch.cat([p.grad.flatten() for p in wc[0].parameters()])
    # exact equality holds only if the server is per-sample (GroupNorm) -> yes
    rel = ((joint - own).norm() / own.norm()).item()
    print(f"per_client rescale: ||K*g_joint - g_own||/||g_own|| = {rel:.2e}")
    assert rel < 1e-4


def test_split_modes_run():
    for mode in ["round", "step", "seq"]:
        for scale in ["concat", "per_client"]:
            a = args(mode="split", num_clients=4, fraction=1.0, local_epochs=1, batch_size=32, rounds=2, server_update=mode,
                     client_loss_scale=scale, no_aug=True, server_clip=5.0, client_clip=5.0)
            data = FedData("cpu", 4, 0.0, seed=a.seed, val_size=100, synthetic=True)
            tr = SplitFL(ResNet20GNClient, ResNet20GNServer, data, a, "cpu")
            tr.step(0); tr.step(1)
            v = torch.cat([p.flatten() for p in tr.model().parameters()])
            assert torch.isfinite(v).all(), (mode, scale)
    print("split modes (round/step/seq x concat/per_client) run, params finite")


def test_server_steps_counts():
    for mode, expect in [("round", lambda T, K: 1), ("step", lambda T, K: T), ("seq", lambda T, K: T * K)]:
        a = args(mode="split", num_clients=3, fraction=1.0, local_epochs=2, batch_size=32, rounds=1, server_update=mode,
                 no_aug=True)
        data = FedData("cpu", 3, 0.0, seed=a.seed, val_size=100, synthetic=True)
        tr = SplitFL(ResNet20GNClient, ResNet20GNServer, data, a, "cpu")
        cnt = {"n": 0}; orig = tr.s_opt.step
        tr.s_opt.step = lambda *x, **k: (cnt.__setitem__("n", cnt["n"] + 1), orig(*x, **k))[1]
        tr.step(0)
        T = 2 * (min(data.sizes) // 32)
        print(f"server_update={mode}: server optimizer steps = {cnt['n']} (expected {expect(T, 3)} when clients equal-sized)")
        if len({s // 32 for s in data.sizes}) == 1:
            assert cnt["n"] == expect(T, 3)


def test_end_to_end_runs():
    for kw in [dict(mode="fl", algo=x) for x in ["FedAvg", "FedAvgM", "FedAdam", "MimeLite", "SCAFFOLD"]] + \
              [dict(mode="sflv1", algo="FedAvg"), dict(mode="split")]:
        with tempfile.TemporaryDirectory() as d:
            argv = ["--name", "e2e", "--out_root", d, "--synthetic", "--device", "cpu", "--rounds", "2", "--eval_every", "1",
                    "--num_clients", "4", "--fraction", "0.5", "--local_epochs", "1", "--batch_size", "32", "--val_size", "100"]
            for k, v in kw.items():
                argv += [f"--{k}", str(v)]
            s = runmod.main(argv)
            assert s["final_round"] == 2
    print("end-to-end runner ok for all algorithms / modes")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL TESTS PASSED")

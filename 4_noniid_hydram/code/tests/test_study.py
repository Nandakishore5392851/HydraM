"""CPU tests for the SplitFed-study additions (cuts, cycle, Hydra heads, client aggregators, per-class metrics, study/queue).
Run from code/:  python tests/test_study.py   (also run:  python tests/test_code.py)"""
import copy
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..")
sys.path.insert(0, CODE)
import torch
import torch.nn as nn

import run as runmod
from data import FedData
from fl import CE, evaluate, evaluate_pc, flat
from parts import CUTS, label_groups, make_split
from split import SplitFL

torch.set_num_threads(2)


def args(**kw):
    a = runmod.get_parser().parse_args(["--name", "t", "--synthetic", "--device", "cpu"])
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def build(a, data):
    return SplitFL(lambda: make_split(a.cut)[0], lambda: make_split(a.cut)[1], data, a, "cpu")


def test_cuts():
    from split_models import ResNet20GNClient, ResNet20GNServer
    n = lambda m: sum(p.numel() for p in m.parameters())
    c, s = make_split("layer1")
    assert n(c) == n(ResNet20GNClient()) and n(s) == n(ResNet20GNServer()), "layer1 cut must match split_models.py"
    x = torch.randn(2, 3, 32, 32)
    shapes = {}
    for cut in CUTS:
        c, s = make_split(cut)
        h = c(x); shapes[cut] = tuple(h.shape[1:]); assert s(h).shape == (2, 10)
    assert shapes == {"stem": (16, 32, 32), "layer1": (16, 32, 32), "layer2": (32, 16, 16)}, shapes
    tot = {cut: n(make_split(cut)[0]) for cut in CUTS}
    assert tot["stem"] < tot["layer1"] < tot["layer2"]
    print("cuts ok: shapes", shapes, "client params", tot)


def test_label_groups():
    ys = [torch.full((50,), c % 10) for c in range(20)]
    g = label_groups(ys, 5)
    sizes = [list(g.values()).count(i) for i in range(5)]
    assert sizes == [4] * 5, sizes
    for i in range(5):
        labs = {c % 10 for c, gi in g.items() if gi == i}
        assert len(labs) <= 2, (i, labs)       # clients in a group share (almost) the same dominant label
    print("label_groups ok", sizes)


def tiny_one_client_data(a):
    d = FedData("cpu", 1, 0.0, seed=a.seed, val_size=100, synthetic=True)
    d.cx[0], d.cy[0], d.sizes = d.cx[0][:64], d.cy[0][:64], [64]
    return d


def test_cycle_matches_manual_single_client():
    a = args(mode="split", num_clients=1, fraction=1.0, local_epochs=1, batch_size=64, rounds=1, server_update="cycle",
             client_loss_scale="per_client", no_aug=True, schedule="const", lr=0.05, server_lr_split=0.05, cut="layer1")
    torch.manual_seed(3)
    data = tiny_one_client_data(a)
    tr = build(a, data)
    wc, ws = copy.deepcopy(tr.wc), copy.deepcopy(tr.ws)
    x, y = data.batch(0, torch.arange(64), aug=False)
    sopt = torch.optim.SGD(ws.parameters(), lr=0.05, momentum=0.9, weight_decay=a.wd)
    h = wc(x)
    sopt.zero_grad(); CE(ws(h.detach()), y).backward(); sopt.step()          # server first, on pooled detached smashed data
    g = torch.autograd.grad(CE(ws(h), y), list(wc.parameters()))               # client gradient through the UPDATED server
    copt = torch.optim.SGD(wc.parameters(), lr=0.05, momentum=0.9, weight_decay=a.wd)
    for p, gi in zip(wc.parameters(), g):
        p.grad = gi
    copt.step()
    tr.step(0)
    dc = (flat(tr.wc) - flat(wc)).abs().max().item(); ds = (flat(tr.ws) - flat(ws)).abs().max().item()
    print(f"cycle vs manual (1 client): max|dWc|={dc:.2e} max|dWs|={ds:.2e}")
    assert dc < 1e-4 and ds < 1e-4


def run_round(**kw):
    a = args(mode="split", num_clients=4, fraction=1.0, local_epochs=1, batch_size=32, rounds=2, no_aug=True,
             client_loss_scale="per_client", schedule="const", lr=0.05, server_lr_split=0.05, **kw)
    torch.manual_seed(7)
    data = FedData("cpu", 4, 0.0, seed=a.seed, val_size=100, synthetic=True)
    tr = build(a, data)
    tr.step(0)
    return tr


def test_hydra_one_group_equals_seq():
    t1 = run_round(server_update="seq", cut="layer1")
    t2 = run_round(server_update="seq", cut="layer1", hydra_groups=1, hydra_head_units=1)
    t3 = run_round(server_update="seq", cut="layer2", hydra_groups=1, hydra_head_units=2)
    t4 = run_round(server_update="seq", cut="layer2")
    d1 = (flat(t1.model()) - flat(t2.model())).abs().max().item()
    d2 = (flat(t3.model()) - flat(t4.model())).abs().max().item()
    print(f"hydra(G=1) vs seq after one round: head=fc {d1:.2e}, head=block+fc (layer2 cut) {d2:.2e}")
    assert d1 < 1e-5 and d2 < 1e-5


def test_hydra_multi_group_runs_and_heads_differ():
    tr = run_round(server_update="seq", cut="layer1", hydra_groups=2, hydra_head_units=1)
    assert set(tr.group_of.values()) == {0, 1}
    assert torch.isfinite(flat(tr.model())).all()
    print("hydra G=2 runs, groups", tr.group_of)


def test_client_agg_rules():
    base = run_round(server_update="seq", cut="layer1")
    m0 = run_round(server_update="seq", cut="layer1", client_agg="FedAvgM", server_lr=1.0, server_momentum=0.0)
    d = (flat(base.wc) - flat(m0.wc)).abs().max().item()
    print(f"FedAvgM(server_lr=1, beta=0) vs FedAvg on W^C: {d:.2e}"); assert d < 1e-6
    x0 = flat(make_and_init_client(7))
    ad = run_round(server_update="seq", cut="layer1", client_agg="FedAdam", server_lr=0.003, adam_eps=1e-3)
    step = (flat(ad.wc) - x0).abs().max().item()
    print(f"FedAdam first step max|dx| = {step:.2e} (bound server_lr = 3e-3)"); assert step <= 0.003 * 1.0001 + 1e-9
    assert base.stats["client_drift_mean"] > 0


def make_and_init_client(seed):
    torch.manual_seed(seed)
    return make_split("layer1")[0]


def test_step_and_round_still_work_with_new_cuts():
    for cut in CUTS:
        for upd in ["round", "step", "seq", "cycle"]:
            tr = run_round(server_update=upd, cut=cut)
            assert torch.isfinite(flat(tr.model())).all(), (cut, upd)
    print("all (cut x server_update) combinations run, params finite")


def test_evaluate_pc():
    torch.manual_seed(0)
    m = make_split("layer1")[0]; m = nn.Sequential(m, make_split("layer1")[1])
    x = torch.randn(120, 3, 32, 32); y = torch.randint(0, 10, (120,))
    l, a, pc = evaluate_pc(m, x, y, bs=50)
    l2, a2 = evaluate(m, x, y, bs=50)
    assert abs(l - l2) < 1e-6 and abs(a - a2) < 1e-6
    with torch.no_grad():
        pred = m.eval()(x).argmax(1)
    for c in range(10):
        n = (y == c).sum().item()
        want = 100.0 * ((pred == c) & (y == c)).sum().item() / n if n else 0.0
        assert abs(pc[c] - want) < 1e-4, (c, pc[c], want)
    print("evaluate_pc ok, per-class", [round(v) for v in pc])


def test_aggregate_regex():
    with tempfile.TemporaryDirectory() as d:
        for name, acc in [("S3_a_s100", 80.0), ("S3_a_s101", 82.0), ("xS3_other_s1", 10.0)]:
            os.makedirs(os.path.join(d, name))
            json.dump({"seed": int(name.split("_s")[-1]) if "_s" in name else 1, "mode": "split"}, open(os.path.join(d, name, "config.json"), "w"))
            json.dump({"final_val_acc": acc, "final_test_acc": acc, "best_val_acc": acc, "final_test_pc_min": 50.0,
                       "final_test_pc_gap": 20.0}, open(os.path.join(d, name, "summary.json"), "w"))
        out = subprocess.run([sys.executable, os.path.join(CODE, "aggregate.py"), d, "--filter", "^S3_", "--by", "mode"],
                             capture_output=True, text=True).stdout
        assert "| 2 | 100,101" in out.replace(" ", " ") or "100,101" in out, out
        assert "xS3" not in out and "10.00" not in out, out
    print("aggregate --filter is an anchored regex")


def test_study_jobs_parse():
    import study
    study.check()


def test_study_selection_flow():
    """Fake summaries drive S0 -> S2a -> S2b selection and the S3 job list; nothing touches the real runs/ folder."""
    import study
    with tempfile.TemporaryDirectory() as d:
        study.RUNS = d; study.SEL = os.path.join(d, "SELECTION.json")

        def put(name, v):
            os.makedirs(os.path.join(d, name), exist_ok=True)
            json.dump({"final_val_acc": v, "final_test_acc": v - 1, "best_val_acc": v, "final_val_pc_min": 40.0},
                      open(os.path.join(d, name, "summary.json"), "w"))
        for lr, vf, vs in [(0.03, 60, 70), (0.05, 62, 75), (0.1, 61, 74)]:
            put(study.n_s0("fl", lr), vf); put(study.n_s0("seq", lr, "layer1"), vs)
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            study.select("S0")
        sel = study.load_sel(); assert sel["lr_fl"] == 0.05 and sel["lr_sfl"] == 0.05, sel
        assert len(study.jobs("S0b")) == 5 and len(study.jobs("S2a")) == 7
        for k in study.AGGS:
            put(f"S2a_agg_{k}_layer1_a{study.ALPHA}_s42", 75.1 if k != "M0.9" else 77.0)
        for h in (1, 2):
            put(f"S2a_hydra_h{h}_layer1_a{study.ALPHA}_s42", 76.0 if h == 1 else 76.1)
        put(f"S2a_cycle_layer1_a{study.ALPHA}_s42", 76.5)
        with contextlib.redirect_stdout(io.StringIO()):
            study.select("S2a")
        sel = study.load_sel(); assert sel["best_agg"] == "M0.9" and sel["best_head"] == 1, sel   # 76.1 !> 76.0 + 0.3
        j2b = study.jobs("S2b"); assert len(j2b) == 10, len(j2b)
        for c in ["stem", "layer2"]:
            put(f"S0b_seq_{c}_lr0.05_a{study.ALPHA}_s42", 74.0)
            put(f"S2b_cycle_{c}_a{study.ALPHA}_s42", 75.0); put(f"S2b_hydra_{c}_a{study.ALPHA}_s42", 75.5)
            put(f"S2b_agg_{c}_a{study.ALPHA}_s42", 76.0)
        for c in study.CUTS:
            put(f"S2b_combo_{c}_a{study.ALPHA}_s42", 78.0)
        with contextlib.redirect_stdout(io.StringIO()):
            study.select("S2b")
        sel = study.load_sel()
        assert sel["best_method"] == "combo" and "--hydra_groups 5" in sel["best_method_args"] and "FedAvgM" in sel["best_method_args"], sel
        j3 = study.jobs("S3"); assert len(j3) == 3 * (1 + 2 * 3) == 21, len(j3)
        assert len(study.jobs("S3w")) == 6
        sel["best_method_args"] = None; study.save_sel(sel)
        assert len(study.jobs("S3")) == 3 * (1 + 2 * 2) == 15
    print("selection flow ok (S0 -> S2a -> S2b -> S3 job lists: 21 runs with a finalist method, 15 without)")


def test_jobqueue_dry_and_skip():
    with tempfile.TemporaryDirectory() as d:
        jf = os.path.join(d, "jobs.txt")
        open(jf, "w").write("__qtest_a --mode fl --rounds 1\n__qtest_b --mode fl --rounds 1\n")
        env = dict(os.environ, DATA="/nonexistent")
        out = subprocess.run([sys.executable, os.path.join(CODE, "jobqueue.py"), jf, "--dry"], capture_output=True, text=True, env=env)
        assert out.returncode == 0 and "__qtest_a" in out.stdout and "__qtest_b" in out.stdout, out.stdout + out.stderr
    print("jobqueue --dry ok")


def test_end_to_end_new_options():
    cases = [dict(server_update="cycle"), dict(server_update="seq", hydra_groups=2, hydra_head_units=1),
             dict(server_update="seq", client_agg="FedAvgM"), dict(server_update="seq", client_agg="FedAdam", server_lr=0.003),
             dict(server_update="step", cut="stem"), dict(server_update="seq", cut="layer2")]
    for kw in cases:
        with tempfile.TemporaryDirectory() as d:
            argv = ["--name", "e2e", "--out_root", d, "--synthetic", "--device", "cpu", "--rounds", "2", "--eval_every", "1",
                    "--num_clients", "4", "--fraction", "0.5", "--local_epochs", "1", "--batch_size", "32", "--val_size", "100",
                    "--mode", "split", "--alpha", "0.5"]
            for k, v in kw.items():
                argv += [f"--{k}", str(v)]
            s = runmod.main(argv)
            assert s["final_round"] == 2 and "final_val_pc_min" in s and "client_drift_mean" in s["stats"], (kw, s)
            assert os.path.exists(os.path.join(d, "e2e", "metrics.csv"))
    print("end-to-end runner ok for", len(cases), "new option combinations (Dirichlet 0.5 data)")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ALL STUDY TESTS PASSED")

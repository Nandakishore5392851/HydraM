"""Runs one experiment. One run = one folder runs/<name>/ with config.json, log.txt, metrics.csv, summary.json.
Validation + test accuracy are logged every --eval_every rounds and at the last round.
Hyperparameters are chosen on val_acc; the reported number is test_acc of the final round."""
import argparse
import csv
import json
import logging
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from data import FedData
from fl import PlainFL, evaluate_pc
from split import SplitFL


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--out_root", default=os.path.join(HERE, "..", "runs"))
    p.add_argument("--mode", default="fl", choices=["fl", "sflv1", "split"])
    p.add_argument("--algo", default="FedAvg", choices=["FedAvg", "FedAvgM", "FedAdam", "MimeLite", "SCAFFOLD"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--num_clients", type=int, default=20)
    p.add_argument("--fraction", type=float, default=0.75)
    p.add_argument("--local_epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.0, help="Dirichlet alpha; 0 = IID")
    # local training
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--schedule", default="cosine", choices=["const", "cosine", "step"])
    p.add_argument("--local_opt", default="sgd", choices=["sgd", "adam"])
    p.add_argument("--no_aug", action="store_true")
    # server side
    p.add_argument("--server_lr", type=float, default=1.0)
    p.add_argument("--server_momentum", type=float, default=0.9, help="FedAvgM beta")
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--adam_eps", type=float, default=1e-3)
    p.add_argument("--adam_bias_correction", action="store_true")
    p.add_argument("--mime_beta", type=float, default=0.9)
    # split
    p.add_argument("--server_update", default="step", choices=["round", "step", "seq", "cycle"])
    p.add_argument("--client_loss_scale", default="per_client", choices=["concat", "per_client"])
    p.add_argument("--server_lr_split", type=float, default=0.05)
    p.add_argument("--server_momentum_split", type=float, default=0.9)
    p.add_argument("--cut", default="layer1", choices=["stem", "layer1", "layer2"],
                   help="where ResNet20-GN is split: stem | layer1 | layer2 (see parts.py)")
    p.add_argument("--client_agg", default="FedAvg", choices=["FedAvg", "FedAvgM", "FedAdam"],
                   help="server-side rule applied to the aggregated client-part delta (split mode); uses --server_lr/--server_momentum/--beta*/--adam_eps")
    p.add_argument("--hydra_groups", type=int, default=0, help="0 = off; G>0 = Hydra-style multi-head server (seq only)")
    p.add_argument("--hydra_head_units", type=int, default=1, help="number of trailing server units that form a head (1 = fc only)")
    p.add_argument("--server_clip", type=float, default=0.0)
    p.add_argument("--client_clip", type=float, default=0.0)
    # infra
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--val_size", type=int, default=5000)
    p.add_argument("--data_dir", default=os.path.join(HERE, "..", "..", "data"))
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--force", action="store_true", help="re-run even if summary.json exists")
    return p


def build(a, device):
    from models import ResNet20_GN
    from split_models import ResNet20GNClient, ResNet20GNServer
    from parts import make_split
    data = FedData(device, a.num_clients, a.alpha, a.seed, a.val_size, a.data_dir, a.synthetic)
    if a.mode == "fl":
        return PlainFL(lambda: ResNet20_GN(10), data, a, device), data
    if a.mode == "sflv1":
        import torch.nn as nn
        return PlainFL(lambda: nn.Sequential(ResNet20GNClient(), ResNet20GNServer(10)), data, a, device), data
    return SplitFL(lambda: make_split(a.cut)[0], lambda: make_split(a.cut)[1], data, a, device), data


def main(argv=None):
    a = get_parser().parse_args(argv)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(a.out_root, a.name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "summary.json")) and not a.force:
        print(f"SKIP {a.name}: summary.json exists (use --force to re-run)")
        return json.load(open(os.path.join(out, "summary.json")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s: %(message)s",
                        handlers=[logging.FileHandler(os.path.join(out, "log.txt")), logging.StreamHandler()], force=True)
    cfg = dict(vars(a)); cfg.update(device=device, torch=torch.__version__)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    torch.manual_seed(a.seed)
    trainer, data = build(a, device)
    logging.info(f"config: {json.dumps(cfg)}")
    rows, t_start = [], time.time()
    for r in range(a.rounds):
        t0 = time.time()
        trainer.step(r)
        if (r + 1) % a.eval_every == 0 or r + 1 == a.rounds:
            m = trainer.eval_models()
            vl, va, vpc = evaluate_pc(m, data.val_x, data.val_y)
            tl, ta, tpc = evaluate_pc(m, data.test_x, data.test_y)
            rows.append(dict(round=r + 1, val_loss=vl, val_acc=va, test_loss=tl, test_acc=ta, sec=time.time() - t0,
                             val_pc_min=min(vpc), val_pc_gap=max(vpc) - min(vpc),
                             test_pc_min=min(tpc), test_pc_gap=max(tpc) - min(tpc),
                             test_pc=";".join(f"{x:.1f}" for x in tpc)))
            logging.info(f"Round {r+1}/{a.rounds}  val {va:.2f}%  test {ta:.2f}%  loss {tl:.4f}  worst-class(val) {min(vpc):.1f}%  ({time.time()-t0:.1f}s)")
            if not (vl == vl) or vl > 50:
                logging.info("diverged (NaN / loss>50); stopping early"); break
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    summ = dict(final_round=rows[-1]["round"], final_val_acc=rows[-1]["val_acc"], final_test_acc=rows[-1]["test_acc"],
                best_val_acc=max(r["val_acc"] for r in rows), final_val_pc_min=rows[-1]["val_pc_min"],
                final_val_pc_gap=rows[-1]["val_pc_gap"], final_test_pc_min=rows[-1]["test_pc_min"],
                final_test_pc_gap=rows[-1]["test_pc_gap"], wall_sec=time.time() - t_start,
                stats=getattr(trainer, "stats", {}))
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    logging.info(f"DONE {json.dumps(summ)}")
    return summ


if __name__ == "__main__":
    main()

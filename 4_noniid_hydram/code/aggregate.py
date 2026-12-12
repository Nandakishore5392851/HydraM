"""Aggregate runs/*/summary.json into mean +/- std tables.
usage: python aggregate.py runs [--filter regex] [--by algo,lr,schedule,...]
Groups runs that differ only in seed. Reports FINAL-round val and test accuracy."""
import argparse
import glob
import json
import os
import re
import statistics as st

KEYS = ["mode", "algo", "alpha", "lr", "momentum", "wd", "schedule", "local_opt", "rounds", "server_lr", "server_momentum",
        "adam_eps", "mime_beta", "server_update", "client_loss_scale", "server_lr_split", "server_momentum_split",
        "server_clip", "client_clip", "cut", "client_agg", "hydra_groups", "hydra_head_units"]

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--filter", default="", help="REGEX (re.search) on the run folder name, e.g. '^s3_'")
ap.add_argument("--by", default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()
by = a.by.split(",") if a.by else KEYS
groups = {}
for d in sorted(glob.glob(os.path.join(a.root, "*"))):
    if not re.search(a.filter, os.path.basename(d)) or not os.path.exists(os.path.join(d, "summary.json")):
        continue
    cfg = json.load(open(os.path.join(d, "config.json"))); s = json.load(open(os.path.join(d, "summary.json")))
    groups.setdefault(tuple((k, cfg.get(k)) for k in by), []).append((cfg["seed"], s))
lines = ["| config | n | seeds | final val % | final TEST % | best val % | worst-class TEST % | class gap TEST |", "|---|--:|---|--:|--:|--:|--:|--:|"]
ms = lambda v: f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
for key, runs in groups.items():
    cfg = ", ".join(f"{k}={v}" for k, v in key)
    lines.append(f"| {cfg} | {len(runs)} | {','.join(str(s) for s, _ in runs)} | {ms([r['final_val_acc'] for _, r in runs])} | "
                 f"{ms([r['final_test_acc'] for _, r in runs])} | {ms([r['best_val_acc'] for _, r in runs])} | "
                 f"{ms([r.get('final_test_pc_min', float('nan')) for _, r in runs])} | {ms([r.get('final_test_pc_gap', float('nan')) for _, r in runs])} |")
txt = "\n".join(lines)
print(txt)
if a.out:
    open(a.out, "w").write(txt + "\n")

"""Experiment stages for the non-IID study. Run from code/.

  python study.py jobs  <STAGE>   write ../runs/jobs_<STAGE>.txt  (one run per line: NAME ARGS...)
  python study.py select <STAGE>  print the val-accuracy table for the stage and update ../runs/SELECTION.json
  python study.py check           parse every job of every stage that can be generated with run.py's parser
Stages: S0 S0b S1 S2a S2b S3 S3w.  Later stages read ../runs/SELECTION.json written by `select` of the earlier ones.
Selection uses final-round validation accuracy (not test). Screening seed 42; final seeds 100, 101, 102.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")
SEL = os.path.join(RUNS, "SELECTION.json")
ALPHA = 0.1                      # Dirichlet alpha
LRS = [0.03, 0.05, 0.1]
CUTS = ["stem", "layer1", "layer2"]
FINAL_SEEDS = [100, 101, 102]
BASE = "--rounds 100 --momentum 0.9 --wd 5e-4 --schedule cosine --client_loss_scale per_client --server_momentum_split 0.9"
NOISE = 0.3                      # val points; a candidate must beat the simpler option by more than this
METHOD_MARGIN = 0.5              # val points a method must beat plain seq by (mean over cuts) to be a finalist


def fl_job(name, lr, alpha, seed, extra=""):
    return f"{name} --mode fl --algo FedAvg --alpha {alpha} --lr {lr} --seed {seed} {BASE} {extra}".strip()


def sfl_job(name, upd, cut, lr, alpha, seed, extra=""):
    return (f"{name} --mode split --server_update {upd} --cut {cut} --alpha {alpha} --lr {lr} --server_lr_split {lr} "
            f"--seed {seed} {BASE} {extra}").strip()


def weak(lr):
    return f"--momentum 0 --wd 0 --schedule const --lr {lr} --server_lr_split {lr} --server_momentum_split 0"


def load_sel():
    return json.load(open(SEL)) if os.path.exists(SEL) else {}


def save_sel(d):
    os.makedirs(RUNS, exist_ok=True)
    json.dump(d, open(SEL, "w"), indent=1)


def val(name):
    p = os.path.join(RUNS, name, "summary.json")
    return json.load(open(p))["final_val_acc"] if os.path.exists(p) else None


def need(sel, *keys):
    for k in keys:
        if k not in sel:
            sys.exit(f"SELECTION.json lacks '{k}': run the earlier stage and `python study.py select <stage>` first")
    return [sel[k] for k in keys]


def n_s0(kind, lr, cut=None):
    return f"S0_fl_lr{lr}_a{ALPHA}_s42" if kind == "fl" else f"S0_seq_{cut}_lr{lr}_a{ALPHA}_s42"


AGGS = {"M0.5": "--client_agg FedAvgM --server_lr 1.0 --server_momentum 0.5",
        "M0.9": "--client_agg FedAvgM --server_lr 1.0 --server_momentum 0.9",
        "A0.003": "--client_agg FedAdam --server_lr 0.003 --adam_eps 0.001",
        "A0.01": "--client_agg FedAdam --server_lr 0.01 --adam_eps 0.001"}
FL_AGG = {"M0.5": "--algo FedAvgM --server_lr 1.0 --server_momentum 0.5",
          "M0.9": "--algo FedAvgM --server_lr 1.0 --server_momentum 0.9",
          "A0.003": "--algo FedAdam --server_lr 0.003 --adam_eps 0.001",
          "A0.01": "--algo FedAdam --server_lr 0.01 --adam_eps 0.001"}


def jobs(stage):
    sel = load_sel(); out = []
    if stage == "S0":      # lr grid, plain FL and SFLV2(seq) at the default cut, alpha 0.1, seed 42
        for lr in LRS:
            out.append(fl_job(n_s0("fl", lr), lr, ALPHA, 42))
            out.append(sfl_job(n_s0("seq", lr, "layer1"), "seq", "layer1", lr, ALPHA, 42))
    elif stage == "S0b":   # baseline map across cuts and server modes at the tuned lr
        (lr,) = need(sel, "lr_sfl")
        for cut in ["stem", "layer2"]:
            out.append(sfl_job(f"S0b_seq_{cut}_lr{lr}_a{ALPHA}_s42", "seq", cut, lr, ALPHA, 42))
        for cut in CUTS:
            out.append(sfl_job(f"S0b_step_{cut}_lr{lr}_a{ALPHA}_s42", "step", cut, lr, ALPHA, 42))
    elif stage == "S1":    # untuned training: does the SplitFed-vs-FL gap depend on tuning?
        for tag, lr in [("weakA", 0.01), ("weakB", 0.05)]:
            out.append(fl_job(f"S1_fl_{tag}_a{ALPHA}_s42", lr, ALPHA, 42, weak(lr)))
            out.append(sfl_job(f"S1_seq_{tag}_layer1_a{ALPHA}_s42", "seq", "layer1", lr, ALPHA, 42, weak(lr)))
    elif stage == "S2a":   # method screening at the default cut
        (lr,) = need(sel, "lr_sfl")
        for k, v in AGGS.items():
            out.append(sfl_job(f"S2a_agg_{k}_layer1_a{ALPHA}_s42", "seq", "layer1", lr, ALPHA, 42, v))
        for h in [1, 2]:
            out.append(sfl_job(f"S2a_hydra_h{h}_layer1_a{ALPHA}_s42", "seq", "layer1", lr, ALPHA, 42,
                               f"--hydra_groups 5 --hydra_head_units {h}"))
        out.append(sfl_job(f"S2a_cycle_layer1_a{ALPHA}_s42", "cycle", "layer1", lr, ALPHA, 42))
    elif stage == "S2b":   # selected methods at the other cuts + combination + FL with the same server rule
        lr_fl, lr, best_agg, best_h = need(sel, "lr_fl", "lr_sfl", "best_agg", "best_head")
        for cut in ["stem", "layer2"]:
            out.append(sfl_job(f"S2b_cycle_{cut}_a{ALPHA}_s42", "cycle", cut, lr, ALPHA, 42))
            out.append(sfl_job(f"S2b_hydra_{cut}_a{ALPHA}_s42", "seq", cut, lr, ALPHA, 42,
                               f"--hydra_groups 5 --hydra_head_units {best_h}"))
        if best_agg:
            for cut in ["stem", "layer2"]:
                out.append(sfl_job(f"S2b_agg_{cut}_a{ALPHA}_s42", "seq", cut, lr, ALPHA, 42, AGGS[best_agg]))
            for cut in CUTS:
                out.append(sfl_job(f"S2b_combo_{cut}_a{ALPHA}_s42", "seq", cut, lr, ALPHA, 42,
                                   f"--hydra_groups 5 --hydra_head_units {best_h} {AGGS[best_agg]}"))
            out.append(fl_job(f"S2b_fl_agg_a{ALPHA}_s42", lr_fl, ALPHA, 42, FL_AGG[best_agg]))
    elif stage == "S3":    # fresh seeds, finalists only
        lr_fl, lr, bm = need(sel, "lr_fl", "lr_sfl", "best_method_args")
        for s in FINAL_SEEDS:
            out.append(fl_job(f"S3_fl_a{ALPHA}_s{s}", lr_fl, ALPHA, s))
            for cut in ["stem", "layer2"]:
                out.append(sfl_job(f"S3_seq_{cut}_a{ALPHA}_s{s}", "seq", cut, lr, ALPHA, s))
                out.append(sfl_job(f"S3_step_{cut}_a{ALPHA}_s{s}", "step", cut, lr, ALPHA, s))
                if bm is not None:
                    out.append(sfl_job(f"S3_method_{cut}_a{ALPHA}_s{s}", "seq", cut, lr, ALPHA, s, bm))
    elif stage == "S3w":   # untuned comparison on the final seeds (plain SGD, lr 0.01, no momentum/wd/schedule)
        for s in FINAL_SEEDS:
            out.append(fl_job(f"S3w_fl_weakA_a{ALPHA}_s{s}", 0.01, ALPHA, s, weak(0.01)))
            out.append(sfl_job(f"S3w_seq_layer2_weakA_a{ALPHA}_s{s}", "seq", "layer2", 0.01, ALPHA, s, weak(0.01)))
    else:
        sys.exit(f"unknown stage {stage}")
    return out


def table(names, title):
    print(f"\n{title}\n| run | final val % | final test % | worst-class val % |\n|---|--:|--:|--:|")
    for n in names:
        p = os.path.join(RUNS, n, "summary.json")
        if not os.path.exists(p):
            print(f"| {n} | MISSING | | |"); continue
        s = json.load(open(p))
        print(f"| {n} | {s['final_val_acc']:.2f} | {s['final_test_acc']:.2f} | {s.get('final_val_pc_min', float('nan')):.1f} |")


def select(stage):
    sel = load_sel()
    if stage == "S0":
        for kind, key in [("fl", "lr_fl"), ("seq", "lr_sfl")]:
            names = [n_s0(kind, lr, "layer1") for lr in LRS]
            table(names, f"S0 lr grid ({kind})")
            vs = [(val(n), lr) for n, lr in zip(names, LRS) if val(n) is not None]
            if len(vs) < len(LRS):
                sys.exit("S0 incomplete")
            sel[key] = max(vs)[1]
        print("\nSELECTED (by final VAL):", {k: sel[k] for k in ["lr_fl", "lr_sfl"]})
    elif stage in ("S0b", "S1", "S3w"):
        if stage == "S0b":
            need(sel, "lr_fl", "lr_sfl")
        table([j.split()[0] for j in jobs(stage)], f"{stage} results (no selection made; read together with S0)")
        return
    elif stage == "S2a":
        (lr,) = need(sel, "lr_sfl")
        base = n_s0("seq", lr, "layer1")
        cands = [("FedAvg", base)] + [(k, f"S2a_agg_{k}_layer1_a{ALPHA}_s42") for k in AGGS]
        table([n for _, n in cands], "S2a client-part aggregator (seq, layer1)")
        bv = val(base); best = max(((val(n) or -1, k) for k, n in cands if k != "FedAvg"))
        sel["best_agg"] = best[1] if best[0] > bv + NOISE else None
        h = {i: val(f"S2a_hydra_h{i}_layer1_a{ALPHA}_s42") for i in (1, 2)}
        table([f"S2a_hydra_h{i}_layer1_a{ALPHA}_s42" for i in (1, 2)] + [f"S2a_cycle_layer1_a{ALPHA}_s42"], "S2a hydra / cycle")
        if None in h.values():
            sys.exit("S2a incomplete")
        sel["best_head"] = 2 if h[2] > h[1] + NOISE else 1
        print("\nSELECTED:", {k: sel[k] for k in ["best_agg", "best_head"]})
    elif stage == "S2b":
        lr, = need(sel, "lr_sfl")
        fam = {"seq": [n_s0("seq", lr, "layer1"), f"S0b_seq_stem_lr{lr}_a{ALPHA}_s42", f"S0b_seq_layer2_lr{lr}_a{ALPHA}_s42"],
               "cycle": [f"S2a_cycle_layer1_a{ALPHA}_s42"] + [f"S2b_cycle_{c}_a{ALPHA}_s42" for c in ["stem", "layer2"]],
               "hydra": [f"S2a_hydra_h{sel['best_head']}_layer1_a{ALPHA}_s42"] + [f"S2b_hydra_{c}_a{ALPHA}_s42" for c in ["stem", "layer2"]]}
        if sel.get("best_agg"):
            fam["agg"] = [f"S2a_agg_{sel['best_agg']}_layer1_a{ALPHA}_s42"] + [f"S2b_agg_{c}_a{ALPHA}_s42" for c in ["stem", "layer2"]]
            fam["combo"] = [f"S2b_combo_{c}_a{ALPHA}_s42" for c in CUTS]
        means = {}
        for f, ns in fam.items():
            table(ns, f"S2b family: {f}")
            vs = [val(n) for n in ns]
            if None in vs:
                sys.exit(f"S2b incomplete for family {f}")
            means[f] = sum(vs) / len(vs)
        print("\nmean val over the cuts:", {k: round(v, 2) for k, v in means.items()})
        cands = {k: v for k, v in means.items() if k != "seq"}
        best = max(cands, key=cands.get)
        beats = cands[best] > means["seq"] + METHOD_MARGIN
        sel["best_method"] = best if beats else None
        extra = {"cycle": "", "hydra": f"--hydra_groups 5 --hydra_head_units {sel['best_head']}",
                 "agg": AGGS.get(sel.get("best_agg") or "", ""),
                 "combo": f"--hydra_groups 5 --hydra_head_units {sel['best_head']} {AGGS.get(sel.get('best_agg') or '', '')}"}[best]
        sel["best_method_args"] = (extra + (" --server_update cycle" if best == "cycle" else "")).strip() if beats else None
        sel["best_method_is_cycle"] = best == "cycle"
        print("\nSELECTED:", {k: sel[k] for k in ["best_method", "best_method_args"]}, f"(beats seq by >{METHOD_MARGIN}: {beats})")
    elif stage == "S3":
        print("S3 is reported with aggregate.py (mean ± std over seeds 100-102): "
              "python aggregate.py ../runs --filter '^S3_' --by mode,server_update,cut,hydra_groups,client_agg,alpha")
        return
    save_sel(sel)


def check():
    sys.path.insert(0, HERE)
    import run
    sel = {"lr_fl": 0.1, "lr_sfl": 0.05, "best_agg": "M0.9", "best_head": 1,
           "best_method_args": "--hydra_groups 5 --hydra_head_units 1 --client_agg FedAvgM --server_lr 1.0 --server_momentum 0.9"}
    global load_sel
    load_sel = lambda: sel
    names, n = set(), 0
    for st in ["S0", "S0b", "S1", "S2a", "S2b", "S3", "S3w"]:
        for j in jobs(st):
            toks = j.split()
            assert toks[0] not in names, f"duplicate name {toks[0]}"
            names.add(toks[0]); run.get_parser().parse_args(["--name", toks[0]] + toks[1:]); n += 1
    print(f"{n} jobs parse OK, all names unique")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "jobs":
        js = jobs(sys.argv[2])
        os.makedirs(RUNS, exist_ok=True)
        p = os.path.join(RUNS, f"jobs_{sys.argv[2]}.txt")
        open(p, "w").write("\n".join(js) + "\n")
        print(f"{len(js)} jobs -> {p}")
    elif cmd == "select":
        select(sys.argv[2])
    elif cmd == "check":
        check()

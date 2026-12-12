"""Paired per-seed differences with t-based p-values and 95% CIs, computed from runs/*/summary.json.
usage (from code/):  python paired_stats.py ../runs --pairs pairs.txt [--seeds 100,101,102] [--key final_test_acc] [--out FILE]
pairs file, one per line ('#' = comment); {s} is replaced by the seed:
    label|A|B            difference d_s = A_s - B_s
    label|A|B|C|D        difference of differences d_s = (A_s - B_s) - (C_s - D_s)
A comparison is called 'established' only if ALL per-seed differences have the same sign AND two-sided p < 0.05.
With n=3 seeds the p-value rests on df=2: treat it as a rough guide."""
import argparse
import json
import math
import os
import statistics as st


def _betacf(a, b, x, it=400, eps=1e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c; c = c if abs(c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def t_quantile(p, df):
    """t such that P(T <= t) = p (p in (0.5,1)), by bisection on the two-sided p-value."""
    target = 2 * (1 - p)
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > target: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def paired(diffs):
    n = len(diffs); m = st.mean(diffs)
    if n < 2:
        return dict(n=n, mean=m, sd=float("nan"), p=float("nan"), lo=float("nan"), hi=float("nan"), established=False)
    sd = st.stdev(diffs); se = sd / math.sqrt(n)
    if se == 0:
        p = 0.0 if m != 0 else 1.0; lo = hi = m
    else:
        t = m / se; p = t_two_sided_p(t, n - 1); tc = t_quantile(0.975, n - 1); lo, hi = m - tc * se, m + tc * se
    same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
    return dict(n=n, mean=m, sd=sd, p=p, lo=lo, hi=hi, established=bool(same and p < 0.05))


def get(root, name, key):
    p = os.path.join(root, name, "summary.json")
    return json.load(open(p))[key] if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("--pairs", required=True)
    ap.add_argument("--seeds", default="100,101,102"); ap.add_argument("--key", default="final_test_acc")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    lines = [f"Paired per-seed differences of `{a.key}` (seeds {a.seeds}); p = two-sided paired t-test (df=n-1, rough for n=3).", "",
             "| comparison | n | mean diff | sd | 95% CI | p | per-seed diffs | established |", "|---|--:|--:|--:|---|--:|---|:-:|"]
    for raw in open(a.pairs):
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        f = raw.split("|"); label, names = f[0], f[1:]
        ds, missing = [], False
        for s in seeds:
            v = [get(a.root, n.format(s=s), a.key) for n in names]
            if any(x is None for x in v):
                missing = True; continue
            ds.append(v[0] - v[1] if len(v) == 2 else (v[0] - v[1]) - (v[2] - v[3]))
        if not ds:
            lines.append(f"| {label} | 0 | MISSING | | | | | |"); continue
        r = paired(ds)
        note = " (some seeds missing)" if missing else ""
        lines.append(f"| {label}{note} | {r['n']} | {r['mean']:+.2f} | {r['sd']:.2f} | [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['p']:.3f} | "
                     f"{', '.join(f'{d:+.2f}' for d in ds)} | {'yes' if r['established'] else 'no'} |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()

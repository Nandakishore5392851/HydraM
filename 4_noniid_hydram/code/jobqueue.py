"""Run the jobs of a jobs file N at a time. Idempotent: a job whose runs/<name>/summary.json exists is skipped.
usage (from code/):  python jobqueue.py ../runs/jobs_S0.txt [--jobs 2] [--dry]
env: DATA (folder containing cifar-10-batches-py), PY (python interpreter, default: the one running this script).
A failing job is logged in ../runs/queue.log and the queue continues."""
import argparse
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.abspath(os.path.join(HERE, "..", "runs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs_file")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    py = os.environ.get("PY") or sys.executable
    data = os.environ.get("DATA", os.path.join(HERE, "..", "..", "data"))
    lines = [l.strip() for l in open(a.jobs_file) if l.strip() and not l.startswith("#")]
    todo = []
    for l in lines:
        name = l.split()[0]
        if os.path.exists(os.path.join(RUNS, name, "summary.json")):
            print(f"skip (done): {name}")
        else:
            todo.append(l)
    os.makedirs(os.path.join(RUNS, "queue_out"), exist_ok=True)
    logf = open(os.path.join(RUNS, "queue.log"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    running = []   # (proc, name, t0)
    log(f"queue start: {len(todo)} to run / {len(lines)} listed, parallel={a.jobs}, python={py}, DATA={data}")
    while todo or running:
        while todo and len(running) < a.jobs:
            l = todo.pop(0); toks = l.split(); name = toks[0]
            cmd = [py, os.path.join(HERE, "run.py"), "--name", name, "--out_root", RUNS, "--data_dir", data] + toks[1:]
            if a.dry:
                print(" ".join(shlex.quote(c) for c in cmd)); continue
            out = open(os.path.join(RUNS, "queue_out", name + ".out"), "w")
            running.append((subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=HERE), name, time.time()))
            log(f"START {name}")
        for item in list(running):
            p, name, t0 = item
            if p.poll() is not None:
                running.remove(item)
                log(f"{'DONE ' if p.returncode == 0 else 'FAIL(' + str(p.returncode) + ')'} {name} in {(time.time() - t0) / 60:.1f} min")
        if a.dry:
            break
        time.sleep(10)
    log("queue finished")


if __name__ == "__main__":
    main()

#!/bin/bash
# Table IV, FL column: small CNN on IID CIFAR-10, 100 clients, 10% per round, 100 rounds,
# 10 local epochs, batch 32, local lr 0.05, seed 42. Uses MPI with NP processes (default 5).
# The logs of the reported runs are in logs/; a rerun writes to logs_rerun/.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NP=${NP:-5}
mkdir -p logs_rerun
for ALGO in FedAvg FedAvgM FedAdam MimeLite SCAFFOLD; do
  $PY - "$ALGO" <<'P'
import json, sys
c = json.load(open("config.json"))
c["fed_config"].update(algorithm=sys.argv[1], fraction_clients=0.1, num_clients=100, num_rounds=100,
                       num_epochs=10, batch_size=32, global_stepsize=1.0, local_stepsize=0.05)
c["global_config"].update(seed=42, device="cuda")
json.dump(c, open("config.json", "w"), indent=3)
P
  mpirun --oversubscribe -np "$NP" $PY -u main.py > "logs_rerun/fl_${ALGO}.log" 2>&1
  echo "$ALGO: $(grep -o 'Accuracy: [0-9.]*%' logs_rerun/fl_${ALGO}.log | tail -1)"
done

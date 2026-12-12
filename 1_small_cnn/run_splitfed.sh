#!/bin/bash
# Table IV, SplitFed column: SplitFedV1 with the small CNN cut after the first conv block,
# same clients and data as run_fl.sh, client lr 0.05, seed 42.
# The logs of the reported runs are in logs/; a rerun writes to logs_rerun/.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs_rerun
run() { $PY run_splitfed.py "$@" > /dev/null 2>&1; }

# FedAvg: the original command line was not saved; the log records lr_server=0.15 and the
# script defaults (SGD server optimizer with momentum 0.9) are assumed here.
run --lr_server 0.15 --log_file logs_rerun/splitfed_FedAvg.log
run --server_optim sgdm     --lr_server 0.15  --server_momentum 0.99 --log_file logs_rerun/splitfed_FedAvgM.log
run --server_optim adam     --lr_server 0.005 --server_momentum 0.9  --log_file logs_rerun/splitfed_FedAdam.log
run --server_optim mimelite --lr_server 0.15  --server_momentum 0.9  --log_file logs_rerun/splitfed_MimeLite.log
# The reported SCAFFOLD run used 90 rounds and diverged.
run --server_optim scaffold --lr_server 0.15  --server_momentum 0.9  --num_rounds 90 --log_file logs_rerun/splitfed_SCAFFOLD.log
for f in logs_rerun/splitfed_*.log; do echo "$f: $(grep Round "$f" | tail -1)"; done

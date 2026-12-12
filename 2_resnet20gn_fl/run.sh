#!/bin/bash
# Table V: plain FL with ResNet20-GN on IID CIFAR-10 (20 clients, 75% per round, 100 rounds, 3 local epochs,
# batch 64, local lr 0.05, seed 42).
# The logs of the reported runs are in logs/; a rerun writes to logs_rerun/.
# FedAdam and MimeLite did not train with the default server lr of 1.0 (the first attempt is kept at the top of
# their logs), so they were rerun with server lr 0.01 and 0.05.
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
mkdir -p logs_rerun
$PY run_fl.py --algorithm FedAvg                    --log_file logs_rerun/fl_FedAvg.log
$PY run_fl.py --algorithm FedAvgM                   --log_file logs_rerun/fl_FedAvgM.log
$PY run_fl.py --algorithm FedAdam  --global_lr 0.01 --log_file logs_rerun/fl_FedAdam.log
$PY run_fl.py --algorithm MimeLite --global_lr 0.05 --log_file logs_rerun/fl_MimeLite.log
$PY run_fl.py --algorithm SCAFFOLD                  --log_file logs_rerun/fl_SCAFFOLD.log

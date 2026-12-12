#!/bin/bash
# FedAvg on IID CIFAR-10, seed 42: local-training ablation and learning-rate sweep.
# a_L4_full_lr0.1 gave the best validation accuracy, so lr 0.1 is used in fl_algorithms.sh.
# a_L4_full_lr0.05 is the FedAvg run at the same learning rate as the SplitFed runs (82.58%).
set -e
cd "$(dirname "$0")/../code"
PY=${PY:-python}
R="$PY run.py --mode fl --algo FedAvg --seed 42 --rounds 100 ${DATA:+--data_dir $DATA}"
$R --name a_L1_sgd_bare   --momentum 0   --wd 0    --schedule const --lr 0.05
$R --name a_L2_sgd_mom    --momentum 0.9 --wd 0    --schedule const --lr 0.05
$R --name a_L3_sgd_mom_wd --momentum 0.9 --wd 5e-4 --schedule const --lr 0.05
for LR in 0.02 0.05 0.1; do
  $R --name a_L4_full_lr$LR --momentum 0.9 --wd 5e-4 --schedule cosine --lr $LR
done
$PY aggregate.py ../runs --filter '^a_' --by momentum,wd,schedule,lr --out ../results/fl_lr_sweep.md

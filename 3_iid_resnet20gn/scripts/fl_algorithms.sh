#!/bin/bash
# Table VI: five FL algorithms with the tuned local training (lr 0.1, momentum 0.9, wd 5e-4, cosine),
# seeds 42, 43, 44. SCAFFOLD diverges and MimeLite stays near chance with this setup.
set -e
cd "$(dirname "$0")/../code"
PY=${PY:-python}
for SEED in 42 43 44; do
  C="$PY run.py --mode fl --seed $SEED --rounds 100 --lr 0.1 --momentum 0.9 --wd 5e-4 --schedule cosine ${DATA:+--data_dir $DATA}"
  $C --name b_FedAvg_s$SEED   --algo FedAvg
  $C --name b_FedAvgM_s$SEED  --algo FedAvgM  --server_lr 1.0 --server_momentum 0.9
  $C --name b_FedAdam_s$SEED  --algo FedAdam  --server_lr 0.01 --adam_eps 0.001
  $C --name b_MimeLite_s$SEED --algo MimeLite --mime_beta 0.9
  $C --name b_SCAFFOLD_s$SEED --algo SCAFFOLD
done
$PY aggregate.py ../runs --filter '^b_' --by algo,lr,schedule --out ../results/fl_algorithms.md

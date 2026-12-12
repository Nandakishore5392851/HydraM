#!/bin/bash
# Table VII: SplitFed with Step and Sequential server updates, cut after Layer1, seed 42.
set -e
cd "$(dirname "$0")/../code"
PY=${PY:-python}
S="$PY run.py --mode split --seed 42 --rounds 100 --lr 0.05 --momentum 0.9 --wd 5e-4 --schedule cosine --client_loss_scale per_client --server_lr_split 0.05 ${DATA:+--data_dir $DATA}"
$S --name f2_step      --server_update step
$S --name f3_seq_sflv2 --server_update seq
$PY aggregate.py ../runs --filter '^f[23]_' --by mode,server_update,lr,server_lr_split --out ../results/splitfed.md

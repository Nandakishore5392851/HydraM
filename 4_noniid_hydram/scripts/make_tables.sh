#!/bin/bash
# Builds the paper tables from runs/*/summary.json.
#   results/final_S3.md      Table VIII (accuracy) and Table XI (worst-class accuracy, class gap)
#   results/untuned_S3w.md   Table X (untuned row)
#   results/paired.md        Table IX and the paired tests in the text
set -e
source "$(dirname "$0")/../env.sh"
cd "$ROOT/code"
"$PY" aggregate.py ../runs --filter '^S3_' --by mode,server_update,cut,hydra_groups,client_agg,client_loss_scale,alpha,lr,algo --out ../results/final_S3.md
"$PY" aggregate.py ../runs --filter '^S3w_' --by mode,server_update,cut,alpha,lr,momentum,wd,schedule --out ../results/untuned_S3w.md
"$PY" paired_stats.py ../runs --pairs pairs.txt --out ../results/paired.md

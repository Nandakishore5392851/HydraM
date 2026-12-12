#!/bin/bash
# Runs one stage of the study and writes its table to results/stage_<STAGE>.md.
# Usage: bash scripts/run_stage.sh S0      (stages in order: S0 S0b S1 S2a S2b S3 S3w)
# Finished runs (runs/<name>/summary.json exists) are skipped, so a stage can be restarted.
set -u
source "$(dirname "$0")/../env.sh"
cd "$ROOT/code"
STAGE=$1
JOBS=${JOBS:-2}    # runs in parallel on one GPU
"$PY" study.py jobs "$STAGE" || exit 1
"$PY" jobqueue.py "../runs/jobs_${STAGE}.txt" --jobs "$JOBS"
"$PY" study.py select "$STAGE" | tee "../results/stage_${STAGE}.md"

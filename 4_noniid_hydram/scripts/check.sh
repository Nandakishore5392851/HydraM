#!/bin/bash
# Checks the environment and runs the CPU tests. Run this once before starting any stage.
set -e
source "$(dirname "$0")/../env.sh"
cd "$ROOT/code"
"$PY" -c "import torch; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
if [ -f "$DATA/cifar-10-batches-py/data_batch_1" ]; then echo "CIFAR-10 found in $DATA"; else echo "CIFAR-10 not found in $DATA (see the README)"; exit 1; fi
"$PY" tests/test_code.py | tail -1
"$PY" tests/test_study.py | tail -1
"$PY" study.py check

#!/bin/bash
# Table VII: centralized training reference (150 epochs, seed 42).
set -e
cd "$(dirname "$0")/../code"
${PY:-python} centralized.py --epochs 150 --log_file ../logs/centralized.log

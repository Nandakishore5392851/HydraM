# Usage: source env.sh   (the scripts in scripts/ do this for you)
# DATA must point to the folder that contains cifar-10-batches-py; PY to a Python with PyTorch.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DATA="${DATA:-$ROOT/../data}"
export PY="${PY:-$(command -v python3 || command -v python)}"
export PYTHONUNBUFFERED=1

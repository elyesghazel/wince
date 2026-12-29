#!/bin/sh
# Run a training script on a machine with a CUDA GPU: training/run.sh train.py --steps 20000
# Data and checkpoints live in $WINCE_DATA (default ~/work/wince).
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
script=$1
shift
exec uv run --group train python -u "training/$script" "$@"

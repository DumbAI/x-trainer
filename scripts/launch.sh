#!/usr/bin/env bash
# Launch a training run on the local 8x H100 node in the background.
#   scripts/launch.sh CONFIG.toml [--section.key=value ...]      (e.g. --train.resume=<ckpt dir>)
# Log: output/runs/<run>/train.log   metrics: output/runs/<run>/metrics.jsonl   plot: scripts/plot_run.py
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=$1; shift
RUN=$(.venv/bin/python -c "import sys, tomllib; print(tomllib.load(open(sys.argv[1], 'rb'))['train']['run_name'])" "$CONFIG")
mkdir -p "output/runs/$RUN"
OMP_NUM_THREADS=1 nohup .venv/bin/torchrun --nproc-per-node 8 -m xtrainer.train "$CONFIG" "$@" \
    >> "output/runs/$RUN/train.log" 2>&1 &
echo "launched pid $! -> output/runs/$RUN/train.log"

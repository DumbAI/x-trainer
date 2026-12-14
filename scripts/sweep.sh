#!/usr/bin/env bash
# Steady-state MFU of one model under several override sets.   scripts/sweep.sh "<base args>" "<variant 1>" ...
# Prints mean MFU / tok/s / peak memory over the last 3 logged steps of each variant.
cd "$(dirname "$0")/.."
base=$1; shift
for v in "$@"; do
  log=$(OMP_NUM_THREADS=1 timeout 1500 .venv/bin/torchrun --nproc-per-node 8 -m xtrainer.train $base $v \
        --train.log_every=1 --train.eval_every=0 --train.ckpt_every=0 --train.run_name=sweep \
        --train.out_dir=output/perf/sweep 2>&1)
  res=$(echo "$log" | grep -E "step +[0-9]+ \|" | tail -3 | python3 -c "
import re, sys
rows = [l for l in sys.stdin if 'MFU' in l]
mfu = [float(re.search(r'MFU ([0-9.]+)%', l).group(1)) for l in rows]
tok = [float(re.search(r'([0-9,]+) tok/s/gpu', l).group(1).replace(',', '')) for l in rows]
mem = re.search(r'mem ([0-9.]+/[0-9.]+) GB', rows[-1]).group(1) if rows else '-'
print(f'MFU {sum(mfu)/len(mfu):5.1f}%  {sum(tok)/len(tok):8,.0f} tok/s/gpu  mem {mem} GB' if rows else 'FAILED')")
  [ "$res" = "FAILED" ] && res="FAILED: $(echo "$log" | grep -oE "OutOfMemoryError|Error: [^\n]{0,120}" | head -1)"
  echo "$res | $v"
  rm -rf output/perf/sweep
done

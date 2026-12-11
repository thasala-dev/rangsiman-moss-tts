#!/usr/bin/env bash
# Measure teacher throughput on the Spark BEFORE the full run (inside the container):
#   bash dgx/bench.sh
# Generates the same 48 sentences at several batch sizes into a scratch dir and
# prints RTF (machine seconds per second of audio; lower is better).
set -euo pipefail
for BS in 1 8 16 32; do
  OUT_DIR=data/bench_bs$BS python scripts/gen_dataset.py --shard 3 --num-shards 500 --limit 48 \
      --batch-size $BS --device cuda 2>&1 | grep -E "^\[" | tail -1 | sed "s/^/bs=$BS /"
done

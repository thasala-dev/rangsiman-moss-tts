#!/usr/bin/env bash
# Full data generation on the DGX Spark (inside the container), resumable:
#   WORKERS=2 BATCH=16 bash dgx/run_gen.sh
# Several worker processes share the one GB10 GPU (128 GB unified memory, each
# worker ~20-30 GB); pick WORKERS/BATCH from dgx/bench.sh results.
set -euo pipefail
WORKERS="${WORKERS:-2}"; BATCH="${BATCH:-16}"; CAND="${CAND:-2}"
mkdir -p data/distill/logs
for i in $(seq 0 $((WORKERS-1))); do
  nohup python scripts/gen_dataset.py --device cuda --batch-size "$BATCH" --candidates "$CAND" \
      --shard "$i" --num-shards "$WORKERS" > "data/distill/logs/gen_shard$i.log" 2>&1 &
done
wait
python scripts/gen_dataset.py --filter-only > data/distill/logs/filter.log 2>&1
tail -12 data/distill/logs/filter.log

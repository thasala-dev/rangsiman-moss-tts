#!/usr/bin/env bash
# Run generation + Whisper filter inside the container until a deadline, then stop both.
#   DEADLINE=05:55 BATCH=8 bash dgx/run_until.sh
set -u
# DEADLINE_EPOCH (seconds) avoids container timezone issues (the image runs in UTC).
if [ -n "${DEADLINE_EPOCH:-}" ]; then END=$DEADLINE_EPOCH; else
  END=$(date -d "${DEADLINE:-05:55}" +%s); [ "$END" -le "$(date +%s)" ] && END=$((END + 86400)); fi
SECS=$((END - $(date +%s)))
mkdir -p data/distill/logs
echo "running for $SECS s (until $(date -d @$END))" | tee -a data/distill/logs/gen.log
timeout -s TERM "$SECS" python3 scripts/gen_dataset.py --device cuda --batch-size "${BATCH:-8}" ${GEN_ARGS:-} \
    >> data/distill/logs/gen.log 2>&1 &
G=$!
timeout -s TERM "$SECS" python3 scripts/gen_dataset.py --filter-only --watch --asr-backend "${ASR_BACKEND:-hf}" --asr-threads "${ASR_THREADS:-6}" \
    >> data/distill/logs/filter.log 2>&1 &
F=$!
wait $G $F
find data/distill/wavs -name "*.part" -delete
echo "stopped at $(date)" | tee -a data/distill/logs/gen.log

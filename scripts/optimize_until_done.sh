#!/usr/bin/env bash
# Run `optimize` on free-tier models across several days.
# optimize exits 3 when a provider's daily quota (or the money) runs out mid-search; everything
# answered so far is in reports/cache, so re-running continues where it stopped.
#
#   scripts/optimize_until_done.sh [start HHMM] [optimize args...]
#   e.g. scripts/optimize_until_done.sh 2330 --reference groq-gpt-oss-120b --judge gemini-flash-lite
set -u
cd "$(dirname "$0")/.."
START="${1:-now}"; shift || true
LOG=reports/optimize_multiday.log
RETRY_MIN="${RETRY_MIN:-60}"
MAX_ROUNDS="${MAX_ROUNDS:-72}"

if [ "$START" != "now" ]; then
  echo "$(date '+%F %T') waiting until $START" | tee -a "$LOG"
  until [ "$(date +%H%M)" -ge "$START" ]; do sleep 60; done
fi

for round in $(seq 1 "$MAX_ROUNDS"); do
  echo "$(date '+%F %T') round $round: optimize $*" | tee -a "$LOG"
  .venv/bin/optimize "$@" >> "$LOG" 2>&1
  code=$?
  echo "$(date '+%F %T') optimize exited with $code" | tee -a "$LOG"
  if [ "$code" -ne 3 ]; then
    exit "$code"   # 0 = met the bar, 2 = reference below bar: finished either way
  fi
  echo "$(date '+%F %T') quota/budget exhausted - retrying in ${RETRY_MIN} min" | tee -a "$LOG"
  sleep $((RETRY_MIN * 60))
done

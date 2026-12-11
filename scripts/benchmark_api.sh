#!/usr/bin/env bash
# Measure p95 /classify latency for repeated leaderboard-sized sandbox batches.
#
# Usage: scripts/benchmark_api.sh [base_url] [request_count] [batch_size] [max_seconds]
set -euo pipefail

BASE_URL="${1:-http://localhost:8080}"
REQUEST_COUNT="${2:-100}"
BATCH_SIZE="${3:-1000}"
MAX_SECONDS="${4:-30}"
TMP_DIR=$(mktemp -d)
PAYLOAD="$TMP_DIR/request.json"
TIMES="$TMP_DIR/times.txt"
cleanup() {
  rm -f -- "$PAYLOAD" "$TIMES" "$TMP_DIR/response.json"
  rmdir -- "$TMP_DIR"
}
trap cleanup EXIT

{
  printf '{"request_id":"staging-benchmark","mode":"sandbox","instances":['
  for ((i = 0; i < BATCH_SIZE; i++)); do
    [[ "$i" -eq 0 ]] || printf ','
    printf '{"FL_DATE":"2025-05-15","CRS_DEP_TIME":930,"CRS_ARR_TIME":1205,'
    printf '"CRS_ELAPSED_TIME":155.0,"DISTANCE":950.0,"OP_UNIQUE_CARRIER":"AA",'
    printf '"ORIGIN":"DFW","DEST":"ORD","ORIGIN_STATE_ABR":"TX","DEST_STATE_ABR":"IL"}'
  done
  printf ']}'
} > "$PAYLOAD"

for ((i = 0; i < REQUEST_COUNT; i++)); do
  elapsed=$(curl -fsS --max-time "$MAX_SECONDS" -o "$TMP_DIR/response.json" \
    -w '%{time_total}' -H 'Content-Type: application/json' \
    --data-binary "@$PAYLOAD" "$BASE_URL/classify") || {
      echo "FAIL: /classify benchmark request $((i + 1))/$REQUEST_COUNT failed or exceeded ${MAX_SECONDS}s" >&2
      exit 1
    }
  printf '%s\n' "$elapsed" >> "$TIMES"
done

p95=$(sort -n "$TIMES" | awk -v n="$REQUEST_COUNT" '
  BEGIN {
    rank = int(0.95 * n)
    if (rank < 0.95 * n) rank++
  }
  NR == rank { printf "%.6f\n", $1; exit }
')
[[ -n "$p95" ]] || { echo "FAIL: could not calculate p95 latency"; exit 1; }
printf 'P95_SECONDS=%s\n' "$p95"

awk -v p95="$p95" -v limit="$MAX_SECONDS" \
  'BEGIN { exit !(p95 < limit) }' || {
    echo "FAIL: p95 latency must be below ${MAX_SECONDS}s" >&2
    exit 1
  }

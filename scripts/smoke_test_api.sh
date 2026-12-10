#!/usr/bin/env bash
# Smoke test for a running inference API: /health answers and /classify returns one valid category.
#
# Usage: scripts/smoke_test_api.sh http://localhost:8000 [timeout_seconds]
# Used by CI on the freshly built image, and by deploy/app/deploy.sh after each deploy on VM3.
set -euo pipefail

BASE_URL="${1:?usage: $0 <base_url> [timeout_seconds]}"
TIMEOUT="${2:-60}"

echo "Waiting for $BASE_URL/health (up to ${TIMEOUT}s)..."
for ((i = 0; i < TIMEOUT; i++)); do
  if HEALTH=$(curl -fsS "$BASE_URL/health" 2>/dev/null); then
    break
  fi
  sleep 1
done
[[ -n "${HEALTH:-}" ]] || { echo "FAIL: /health did not answer within ${TIMEOUT}s"; exit 1; }
echo "health: $HEALTH"

# mode sandbox: a deploy check on VM3 must not add a flight to the live monitoring logs (D-013)
RESPONSE=$(curl -fsS -X POST "$BASE_URL/classify" -H "Content-Type: application/json" -d '{
  "request_id": "smoke-test", "mode": "sandbox",
  "instances": [{
    "FL_DATE": "2025-05-15", "CRS_DEP_TIME": 930, "CRS_ARR_TIME": 1205,
    "CRS_ELAPSED_TIME": 155.0, "DISTANCE": 950.0, "OP_UNIQUE_CARRIER": "AA",
    "ORIGIN": "DFW", "DEST": "ORD", "ORIGIN_STATE_ABR": "TX", "DEST_STATE_ABR": "IL"
  }]
}')
echo "classify: $RESPONSE"

if ! grep -Eq '"classifications":\["(on_time|moderate_delay|severe_delay)"\]' <<<"$RESPONSE"; then
  echo "FAIL: /classify did not return exactly one valid category"
  exit 1
fi
echo "OK"

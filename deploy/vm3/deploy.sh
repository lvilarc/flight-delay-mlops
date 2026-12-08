#!/usr/bin/env bash
# Runs ON VM3, started by .github/workflows/deploy.yml over SSH (D-022):
#
#   ssh deploy@<vm3> bash /opt/flight-delay-mlops/deploy/deploy.sh <api image> <model version>
#
# Before calling it, the workflow has loaded the API image into VM3's Docker, put the exported
# model in $ROOT/model.new and this folder's files (this script, docker-compose.yml,
# smoke_test_api.sh) in $ROOT/deploy. Then:
#
#   1. the current model becomes model.prev and model.new becomes model;
#   2. the API container is recreated with the new image (compose project "flight-api");
#   3. /health must report the new model version, and the smoke test must pass on /classify;
#   4. if a check fails, the previous model and image are put back and the script exits 1.
#
# $ROOT/deployed.env records what is live (image and version): the next deploy rolls back to it.
set -euo pipefail

IMAGE="${1:?usage: $0 <api image> <model version>}"
VERSION="${2:?usage: $0 <api image> <model version>}"
ROOT=/opt/flight-delay-mlops
PORT=8080                                         # published by docker-compose.yml
STATE="$ROOT/deployed.env"
CONTAINER=flight-api-leaderboard

compose() {
  # The API container from docker-compose.yml, run with the given image.
  API_IMAGE="$1" docker compose -p flight-api -f "$ROOT/deploy/docker-compose.yml" up -d --force-recreate
}

check() {
  # The served model is VERSION, and /classify answers (sandbox request, kept out of monitoring).
  local health=""
  for _ in $(seq 60); do
    health=$(curl -fsS "http://localhost:$PORT/health" 2>/dev/null) && break
    sleep 1
  done
  echo "health: $health"
  grep -q "\"model_version\":\"$1\"" <<<"$health" || { echo "FAIL: /health does not report model v$1"; return 1; }
  bash "$ROOT/deploy/smoke_test_api.sh" "http://localhost:$PORT"
}

[[ -d "$ROOT/model.new" ]] || { echo "FAIL: $ROOT/model.new was not uploaded"; exit 1; }
DEPLOYED_IMAGE=flight-api:leaderboard-contract      # the manual bootstrap of D-020
DEPLOYED_VERSION=unknown
[[ -f "$STATE" ]] && source "$STATE"
echo "Live: $DEPLOYED_IMAGE, model v$DEPLOYED_VERSION. Deploying: $IMAGE, model v$VERSION."

# The D-020 container was started from another compose project with the same container name
project=$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project" }}' "$CONTAINER" 2>/dev/null || true)
if [[ -n "$project" && "$project" != "flight-api" ]]; then
  echo "Removing $CONTAINER from compose project '$project' (manual deploy, D-020)"
  docker rm -f "$CONTAINER" > /dev/null
fi

rm -rf "$ROOT/model.prev"
[[ -d "$ROOT/model" ]] && mv "$ROOT/model" "$ROOT/model.prev"
mv "$ROOT/model.new" "$ROOT/model"
compose "$IMAGE"

if check "$VERSION"; then
  printf 'DEPLOYED_IMAGE=%s\nDEPLOYED_VERSION=%s\n' "$IMAGE" "$VERSION" > "$STATE"
  rm -rf "$ROOT/model.prev"
  docker image prune -f > /dev/null
  echo "Deployed $IMAGE with model v$VERSION."
  exit 0
fi

echo "Deploy failed, rolling back to $DEPLOYED_IMAGE with model v$DEPLOYED_VERSION."
docker logs --tail 50 "$CONTAINER" || true
rm -rf "$ROOT/model.failed"
mv "$ROOT/model" "$ROOT/model.failed"
[[ -d "$ROOT/model.prev" ]] && mv "$ROOT/model.prev" "$ROOT/model"
compose "$DEPLOYED_IMAGE"
check "$DEPLOYED_VERSION" || echo "WARNING: the rollback did not pass its checks either."
exit 1

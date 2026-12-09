#!/usr/bin/env bash
# Runs ON VM3, started by .github/workflows/deploy.yml over SSH (D-022):
#
#   ssh deploy@<vm3> bash /opt/flight-delay-mlops/deploy/deploy.sh <api image> <monitor image> <model version>
#
# Before calling it, the workflow has loaded both images into VM3's Docker, put the exported model
# in $ROOT/model.new, the champion's monitoring files in $ROOT/monitoring.new, and this folder's
# files (this script, docker-compose.yml, smoke_test_api.sh) in $ROOT/deploy. Then:
#
#   1. model and monitoring become model.prev and monitoring.prev, and the .new folders take
#      their place;
#   2. the containers are recreated: api and monitor with the new images, prometheus and grafana with
#      the config shipped in prometheus/ and grafana/ (compose project "flight-api");
#   3. the API's /health must report the new model version and the smoke test must pass on
#      /classify; the monitor's /metrics must report files of the same version;
#   4. if a check fails, the previous folders and images are put back and the script exits 1.
#
# $ROOT/deployed.env records what is live (images and version): the next deploy rolls back to it.
set -euo pipefail

USAGE="usage: $0 <api image> <monitor image> <model version>"
API_IMAGE="${1:?$USAGE}"
MONITOR_IMAGE="${2:?$USAGE}"
VERSION="${3:?$USAGE}"
ROOT=/opt/flight-delay-mlops
API_PORT=8080                                     # published by docker-compose.yml
MONITOR_PORT=9105                                 # published on VM3's localhost only
STATE="$ROOT/deployed.env"
CONTAINER=flight-api-leaderboard
FOLDERS=(model monitoring)                        # swapped together: the monitoring files belong to the model

compose() {
  # Both containers of docker-compose.yml, with the given images.
  API_IMAGE="$1" MONITOR_IMAGE="$2" docker compose -p flight-api -f "$ROOT/deploy/docker-compose.yml" \
    up -d --force-recreate
}

check() {
  # The API serves model $1 and answers /classify (sandbox request, kept out of monitoring), and
  # the monitor has the files of model $1.
  local health="" metrics=""
  for _ in $(seq 60); do
    health=$(curl -fsS "http://localhost:$API_PORT/health" 2>/dev/null) && break
    sleep 1
  done
  echo "health: $health"
  grep -q "\"model_version\":\"$1\"" <<<"$health" || { echo "FAIL: /health does not report model v$1"; return 1; }
  bash "$ROOT/deploy/smoke_test_api.sh" "http://localhost:$API_PORT"

  for _ in $(seq 60); do
    metrics=$(curl -fsS "http://localhost:$MONITOR_PORT/metrics" 2>/dev/null) \
      && grep -Eq "^flight_monitor_files_model_version $1(\.0)?$" <<<"$metrics" && break
    sleep 1
  done
  grep -Eq "^flight_monitor_files_model_version $1(\.0)?$" <<<"$metrics" \
    || { echo "FAIL: the monitor's /metrics does not report the files of model v$1"; return 1; }
  echo "monitor: files of model v$1, $(grep -E '^flight_monitor_flights_read ' <<<"$metrics" || echo 'no round yet')"
}

for folder in "${FOLDERS[@]}"; do
  [[ -d "$ROOT/$folder.new" ]] || { echo "FAIL: $ROOT/$folder.new was not uploaded"; exit 1; }
done
DEPLOYED_IMAGE=flight-api:leaderboard-contract      # the manual bootstrap of D-020
DEPLOYED_MONITOR_IMAGE=""
DEPLOYED_VERSION=unknown
[[ -f "$STATE" ]] && source "$STATE"
echo "Live: $DEPLOYED_IMAGE, ${DEPLOYED_MONITOR_IMAGE:-no monitor}, model v$DEPLOYED_VERSION."
echo "Deploying: $API_IMAGE, $MONITOR_IMAGE, model v$VERSION."

# Containers started by hand (the D-020 API, a monitor tried out on VM3) belong to another compose
# project but use the same names: remove them so this project can create its own
for name in "$CONTAINER" flight-monitor; do
  docker container inspect "$name" > /dev/null 2>&1 || continue
  project=$(docker inspect -f '{{ index .Config.Labels "com.docker.compose.project" }}' "$name")
  if [[ "$project" != "flight-api" ]]; then
    echo "Removing $name from compose project '${project:-none, docker run}' (started by hand)"
    docker rm -f "$name" > /dev/null
  fi
done

for folder in "${FOLDERS[@]}"; do
  rm -rf "$ROOT/$folder.prev"
  [[ -d "$ROOT/$folder" ]] && mv "$ROOT/$folder" "$ROOT/$folder.prev"
  mv "$ROOT/$folder.new" "$ROOT/$folder"
done
compose "$API_IMAGE" "$MONITOR_IMAGE"

if check "$VERSION"; then
  # Prometheus and Grafana only watch: a slow start is reported, never a reason to roll back
  for _ in $(seq 60); do curl -fsS "http://localhost:9090/-/ready" > /dev/null 2>&1 && break; sleep 1; done
  curl -fsS "http://localhost:9090/-/ready" > /dev/null 2>&1 && echo "prometheus: ready" \
    || echo "WARNING: Prometheus is not ready (docker logs flight-prometheus)"
  printf 'DEPLOYED_IMAGE=%s\nDEPLOYED_MONITOR_IMAGE=%s\nDEPLOYED_VERSION=%s\n' \
    "$API_IMAGE" "$MONITOR_IMAGE" "$VERSION" > "$STATE"
  for folder in "${FOLDERS[@]}"; do
    rm -rf "$ROOT/$folder.prev" || echo "WARNING: could not remove $ROOT/$folder.prev (owner?)"
  done
  docker image prune -f > /dev/null
  echo "Deployed $API_IMAGE and $MONITOR_IMAGE with model v$VERSION."
  exit 0
fi

echo "Deploy failed, rolling back to $DEPLOYED_IMAGE with model v$DEPLOYED_VERSION."
docker logs --tail 50 "$CONTAINER" || true
docker logs --tail 20 flight-monitor || true
for folder in "${FOLDERS[@]}"; do
  rm -rf "$ROOT/$folder.failed"
  mv "$ROOT/$folder" "$ROOT/$folder.failed"
  [[ -d "$ROOT/$folder.prev" ]] && mv "$ROOT/$folder.prev" "$ROOT/$folder"
done
if [[ -n "$DEPLOYED_MONITOR_IMAGE" ]]; then
  compose "$DEPLOYED_IMAGE" "$DEPLOYED_MONITOR_IMAGE"
  check "$DEPLOYED_VERSION" || echo "WARNING: the rollback did not pass its checks either."
else
  # Before the first deploy with monitoring there was no monitor to go back to: the API alone
  docker rm -f flight-monitor > /dev/null 2>&1 || true
  API_IMAGE="$DEPLOYED_IMAGE" MONITOR_IMAGE=none docker compose -p flight-api \
    -f "$ROOT/deploy/docker-compose.yml" up -d --force-recreate api
fi
exit 1

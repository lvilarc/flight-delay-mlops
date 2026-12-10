#!/usr/bin/env bash
# Runs ON the target VM (VM2 staging, VM3 production), started by .github/workflows/deploy.yml over
# SSH (D-022, D-023). Both VMs run the same script and compose file from this folder:
#
#   ssh deploy@<vm> bash /opt/flight-delay-mlops/deploy/deploy.sh <api image> <monitor image> <model version>
#
# Before calling it, the workflow has loaded both images into the VM's Docker, put the exported model
# in $ROOT/model.new, the champion's monitoring files in $ROOT/monitoring.new, and this folder's
# files (this script, docker-compose.yml, smoke_test_api.sh, the Prometheus and Grafana config) in
# $ROOT/deploy. Then:
#
#   1. model and monitoring become model.prev and monitoring.prev, and the .new folders take
#      their place;
#   2. api and monitor are recreated with the new images (compose project "flight-api");
#   3. the API's /health must report the new model version and the smoke test must pass on
#      /classify; the monitor's /metrics must report files of the same version;
#   4. if a check fails, the previous folders and images are put back and the script exits 1;
#   5. if they pass, Prometheus, node-exporter and Grafana are recreated with the config just shipped (D-017).
#      They only watch: if they do not start, the deploy warns but stays, it never rolls back.
#
# $ROOT/deployed.env records what is live (images and version): the next deploy rolls back to it.
set -euo pipefail

USAGE="usage: $0 <api image> <monitor image> <model version>"
API_IMAGE="${1:?$USAGE}"
MONITOR_IMAGE="${2:?$USAGE}"
VERSION="${3:?$USAGE}"
ROOT=/opt/flight-delay-mlops
# The arguments end up in deployed.env, which the next deploy sources: accept only image names and
# a version number, so nothing else can ever be written there and run
IMAGE_RE='^[A-Za-z0-9._/:@-]+$'
[[ "$API_IMAGE" =~ $IMAGE_RE && "$MONITOR_IMAGE" =~ $IMAGE_RE ]] || { echo "FAIL: invalid image name"; exit 2; }
[[ "$VERSION" =~ ^[0-9]+$ ]] || { echo "FAIL: invalid model version '$VERSION'"; exit 2; }

# One deploy at a time on this VM, even outside the workflow's concurrency (a run by hand): two
# would swap the same folders and overwrite each other's .prev. Released when the script exits.
exec 9>"$ROOT/.deploy.lock"
flock -n 9 || { echo "FAIL: another deploy is running on this VM"; exit 1; }
API_PORT=8080                                     # published by docker-compose.yml
MONITOR_PORT=9105                                 # published on the VM's localhost only
STATE="$ROOT/deployed.env"
CONTAINER=flight-api-leaderboard
FOLDERS=(model monitoring)                        # swapped together: the monitoring files belong to the model

compose() {
  # The release's two containers, api and monitor, with the given images.
  API_IMAGE="$1" MONITOR_IMAGE="$2" docker compose -p flight-api -f "$ROOT/deploy/docker-compose.yml" \
    up -d --force-recreate api monitor
}

observability() {
  # Prometheus and Grafana, recreated so they read the config and rules just shipped (a changed
  # bind-mounted file alone does not restart them). Their data is in named volumes and survives.
  # node-exporter is started apart, so a problem with it does not stop the other two.
  API_IMAGE="$API_IMAGE" MONITOR_IMAGE="$MONITOR_IMAGE" docker compose -p flight-api \
    -f "$ROOT/deploy/docker-compose.yml" up -d --force-recreate node-exporter \
    || echo "WARNING: node-exporter did not start: no CPU, memory or disk metrics of this VM"
  API_IMAGE="$API_IMAGE" MONITOR_IMAGE="$MONITOR_IMAGE" docker compose -p flight-api \
    -f "$ROOT/deploy/docker-compose.yml" up -d --force-recreate prometheus grafana \
    || { echo "WARNING: Prometheus and Grafana did not start (docker compose logs prometheus grafana)"; return 0; }
  local name url
  for name in prometheus grafana; do
    [[ $name == prometheus ]] && url="http://localhost:9090/-/ready" || url="http://localhost:3000/api/health"
    for _ in $(seq 60); do curl -fsS --max-time 3 "$url" > /dev/null 2>&1 && break; sleep 1; done
    curl -fsS --max-time 3 "$url" > /dev/null 2>&1 && echo "$name: ready" \
      || echo "WARNING: $name is not ready (docker logs flight-$name)"
  done
}

check() {
  # The API serves model $1 and answers /classify (sandbox request, kept out of monitoring), and
  # the monitor has the files of model $1. It runs as an `if` condition, where set -e is off, so
  # every step that can fail ends in `|| { ...; return 1; }`.
  local health="" metrics=""
  for _ in $(seq 60); do
    health=$(curl -fsS --max-time 3 "http://localhost:$API_PORT/health" 2>/dev/null) && break
    sleep 1
  done
  echo "health: $health"
  # "model_version":"9", with or without spaces or quotes
  grep -Eq "\"model_version\" *: *\"?$1\"? *[,}]" <<<"$health" || { echo "FAIL: /health does not report model v$1"; return 1; }
  bash "$ROOT/deploy/smoke_test_api.sh" "http://localhost:$API_PORT" \
    || { echo "FAIL: smoke test on /classify"; return 1; }

  for _ in $(seq 60); do
    metrics=$(curl -fsS --max-time 3 "http://localhost:$MONITOR_PORT/metrics" 2>/dev/null) \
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
DEPLOYED_IMAGE=""                                   # none yet: the first deploy on this VM
DEPLOYED_MONITOR_IMAGE=""
DEPLOYED_VERSION=none
[[ -f "$STATE" ]] && source "$STATE"
echo "Live: ${DEPLOYED_IMAGE:-nothing deployed by this script yet}, model v$DEPLOYED_VERSION."
echo "Deploying: $API_IMAGE, $MONITOR_IMAGE, model v$VERSION."

# The rollback recreates the previous images from this VM's Docker (it cannot pull, D-012): if one
# is gone, stop now, while nothing has changed, rather than start a deploy that cannot be undone
for image in $DEPLOYED_IMAGE $DEPLOYED_MONITOR_IMAGE; do
  docker image inspect "$image" > /dev/null 2>&1 \
    || { echo "FAIL: previous image $image is missing, so a rollback would be impossible"; exit 1; }
done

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

# compose is inside the condition too: if `up` fails (image not loaded, port taken), set -e would
# stop the script here with the folders already swapped, and the rollback below would never run
if compose "$API_IMAGE" "$MONITOR_IMAGE" && check "$VERSION"; then
  # %q quotes for the shell; the rename means a half-written file never replaces the good one
  printf 'DEPLOYED_IMAGE=%q\nDEPLOYED_MONITOR_IMAGE=%q\nDEPLOYED_VERSION=%q\n' \
    "$API_IMAGE" "$MONITOR_IMAGE" "$VERSION" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
  for folder in "${FOLDERS[@]}"; do
    rm -rf "$ROOT/$folder.prev" || echo "WARNING: could not remove $ROOT/$folder.prev (owner?)"
  done
  # Keep only this release's and the previous one's images (the next rollback's); `prune -a` would
  # also remove images of anything else on the VM
  docker image ls --format '{{.Repository}}:{{.Tag}}' | grep -E '/flight-(api|monitor):' \
    | grep -vxF -e "$API_IMAGE" -e "$MONITOR_IMAGE" -e "${DEPLOYED_IMAGE:-none}" -e "${DEPLOYED_MONITOR_IMAGE:-none}" \
    | xargs -r docker rmi > /dev/null 2>&1 || true
  docker image prune -f > /dev/null
  observability
  echo "Deployed $API_IMAGE and $MONITOR_IMAGE with model v$VERSION."
  exit 0
fi

echo "Deploy failed, rolling back to ${DEPLOYED_IMAGE:-nothing (first deploy)} with model v$DEPLOYED_VERSION."
docker logs --tail 50 "$CONTAINER" || true
docker logs --tail 20 flight-monitor || true
for folder in "${FOLDERS[@]}"; do
  rm -rf "$ROOT/$folder.failed"
  mv "$ROOT/$folder" "$ROOT/$folder.failed"
  [[ -d "$ROOT/$folder.prev" ]] && mv "$ROOT/$folder.prev" "$ROOT/$folder"
done
if [[ -n "$DEPLOYED_IMAGE" && -n "$DEPLOYED_MONITOR_IMAGE" ]]; then
  compose "$DEPLOYED_IMAGE" "$DEPLOYED_MONITOR_IMAGE" \
    || { echo "FAIL: could not restart the previous images; the VM needs a look"; exit 1; }
  check "$DEPLOYED_VERSION" || echo "WARNING: the rollback did not pass its checks either."
else
  # Nothing this script deployed before (a new VM): stop the broken containers rather than serve them
  echo "No previous deploy to go back to: stopping the new containers."
  API_IMAGE=none MONITOR_IMAGE=none docker compose -p flight-api -f "$ROOT/deploy/docker-compose.yml" \
    rm -sf api monitor || echo "WARNING: could not stop the new containers"
fi
exit 1

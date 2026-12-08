#!/usr/bin/env bash
set -euo pipefail

COMMIT="${1:?usage: deploy-release.sh <commit-sha> <model-version> <run-id> <run-attempt>}"
MODEL_VERSION="${2:?usage: deploy-release.sh <commit-sha> <model-version> <run-id> <run-attempt>}"
RUN_ID="${3:?usage: deploy-release.sh <commit-sha> <model-version> <run-id> <run-attempt>}"
RUN_ATTEMPT="${4:?usage: deploy-release.sh <commit-sha> <model-version> <run-id> <run-attempt>}"

[[ "$COMMIT" =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid API image commit: $COMMIT" >&2; exit 2; }
[[ "$MODEL_VERSION" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid model version: $MODEL_VERSION" >&2; exit 2; }
[[ "$RUN_ID" =~ ^[0-9]+$ && "$RUN_ATTEMPT" =~ ^[0-9]+$ ]] || {
  echo "Invalid GitHub Actions run identifier." >&2
  exit 2
}

ROOT="/opt/flight-delay-mlops"
COMPOSE_DIR="$ROOT/deploy/vm3"
COMPOSE_FILE="$COMPOSE_DIR/docker-compose.yml"
ENV_FILE="$COMPOSE_DIR/.env"
STAGING_DIR="/tmp/flight-delay-deploy-${RUN_ID}-${RUN_ATTEMPT}"
MODEL_STAGE="$ROOT/releases/.staging-${COMMIT}-${MODEL_VERSION}-${RUN_ID}-${RUN_ATTEMPT}"
MODEL_RELEASE="$ROOT/releases/${COMMIT}-${MODEL_VERSION}-${RUN_ID}-${RUN_ATTEMPT}"
IMAGE_SOURCE="localhost:5001/flight-api:${COMMIT}"
IMAGE_LOCAL="flight-api:${COMMIT}"

for required in "$STAGING_DIR/model.tar.gz" "$STAGING_DIR/docker-compose.yml" \
  "$STAGING_DIR/smoke_test_api.sh"; do
  [[ -f "$required" ]] || { echo "Missing deployment input: $required" >&2; exit 1; }
done
[[ -f "$COMPOSE_FILE" ]] || { echo "Existing Compose file not found: $COMPOSE_FILE" >&2; exit 1; }
[[ ! -e "$MODEL_RELEASE" ]] || { echo "Release path already exists: $MODEL_RELEASE" >&2; exit 1; }

docker image inspect "$IMAGE_SOURCE" >/dev/null
mkdir -p "$ROOT/releases" "$MODEL_STAGE" "$COMPOSE_DIR"
tar -xzf "$STAGING_DIR/model.tar.gz" -C "$MODEL_STAGE"
[[ -f "$MODEL_STAGE/MLmodel" ]] || { echo "Model archive has no MLmodel file." >&2; exit 1; }
[[ "$(cat "$MODEL_STAGE/.model_version")" == "$MODEL_VERSION" ]] || {
  echo "Model archive version does not match requested version $MODEL_VERSION." >&2
  exit 1
}
mv "$MODEL_STAGE" "$MODEL_RELEASE"
docker image tag "$IMAGE_SOURCE" "$IMAGE_LOCAL"

BACKUP_DIR="$(mktemp -d "$ROOT/releases/.rollback-${RUN_ID}.XXXXXX")"
cp "$COMPOSE_FILE" "$BACKUP_DIR/docker-compose.yml"
HAD_ENV=0
if [[ -f "$ENV_FILE" ]]; then
  cp "$ENV_FILE" "$BACKUP_DIR/.env"
  HAD_ENV=1
fi

DEPLOY_STARTED=0
DEPLOY_COMPLETE=0
rollback_on_failure() {
  status=$?
  trap - EXIT
  if [[ "$status" -ne 0 && "$DEPLOY_STARTED" -eq 1 ]]; then
    echo "Deployment failed; restoring the previous Compose configuration." >&2
    set +e
    cp "$BACKUP_DIR/docker-compose.yml" "$COMPOSE_FILE"
    if [[ "$HAD_ENV" -eq 1 ]]; then
      cp "$BACKUP_DIR/.env" "$ENV_FILE"
    else
      rm -f "$ENV_FILE"
    fi
    (cd "$COMPOSE_DIR" && docker compose up -d)
    rollback_status=$?
    if [[ "$rollback_status" -ne 0 ]]; then
      echo "Automatic container rollback failed; inspect the VM3 Compose service." >&2
    fi
    set -e
  fi
  if [[ "$status" -eq 0 && "$DEPLOY_COMPLETE" -eq 1 ]]; then
    rm -rf "$STAGING_DIR" "$BACKUP_DIR"
  fi
  exit "$status"
}
trap rollback_on_failure EXIT

DEPLOY_STARTED=1
install "$STAGING_DIR/docker-compose.yml" "$COMPOSE_DIR/docker-compose.yml.new"
mv "$COMPOSE_DIR/docker-compose.yml.new" "$COMPOSE_FILE"
printf 'API_IMAGE=%s\nMODEL_HOST_PATH=%s\n' "$IMAGE_LOCAL" "$MODEL_RELEASE" > "$ENV_FILE.new"
mv "$ENV_FILE.new" "$ENV_FILE"
(cd "$COMPOSE_DIR" && docker compose config --quiet)

(cd "$COMPOSE_DIR" && docker compose up -d)

HEALTH=""
for _ in $(seq 1 60); do
  if HEALTH="$(curl -fsS --max-time 3 http://127.0.0.1:8080/health 2>/dev/null)"; then
    if python3 -c '
import json, sys
health = json.loads(sys.argv[1])
expected = sys.argv[2]
if not health.get("model_loaded") or str(health.get("model_version")) != expected:
    raise SystemExit(1)
' "$HEALTH" "$MODEL_VERSION"; then
      break
    fi
  fi
  HEALTH=""
  sleep 2
done
[[ -n "$HEALTH" ]] || {
  echo "New API did not become healthy with model version $MODEL_VERSION." >&2
  (cd "$COMPOSE_DIR" && docker compose logs --tail=100 api) >&2
  exit 1
}

bash "$STAGING_DIR/smoke_test_api.sh" http://127.0.0.1:8080 60
(cd "$COMPOSE_DIR" && docker compose ps)
echo "Deployed API commit $COMMIT with model version $MODEL_VERSION."

DEPLOY_COMPLETE=1
trap - EXIT
if ! rm -rf "$STAGING_DIR" "$BACKUP_DIR"; then
  echo "Deployment succeeded, but temporary files could not be fully removed." >&2
fi

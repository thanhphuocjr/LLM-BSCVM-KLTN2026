#!/usr/bin/env bash
# Control the GPU inference server (Qwen2.5-Coder-14B v13 detector API) from this Mac.
#
#   ./scripts/gpu_server.sh start     start the v13 API on GPU 0      (remote: gpu_server/service.sh start)
#   ./scripts/gpu_server.sh stop      stop it and free GPU 0 VRAM     (remote: service.sh stop)
#   ./scripts/gpu_server.sh status    service state + VRAM            (remote: service.sh status)
#   ./scripts/gpu_server.sh logs      follow the API log              (remote: service.sh logs)
#   ./scripts/gpu_server.sh deploy    rsync gpu_server/ + data/detector_dataset/ (v12 dataset) to the server
#   ./scripts/gpu_server.sh pull      fetch the trained adapter into models/ and the v13 training logs into
#                             data/results/detector_v13_training/
#
# SSH target comes from .env (GPU_SSH_USER, GPU_SSH_HOST, GPU_SSH_PORT, GPU_REMOTE_DIR); see .env.example.
# A variable set in the shell wins for one call, e.g.  GPU_SSH_HOST=<other-host> ./scripts/gpu_server.sh status
set -euo pipefail
cd "$(dirname "$0")/.."                      # repo root

# Value of KEY: shell variable if set, otherwise the last KEY=... line of .env (quotes stripped), otherwise $2.
env_get() {
  local key="$1" fallback="${2:-}" value=""
  if [[ -n "${!key:-}" ]]; then
    printf '%s' "${!key}"
    return
  fi
  if [[ -f .env ]]; then
    value="$(grep -E "^[[:space:]]*${key}=" .env | tail -n 1 | cut -d= -f2- | sed -E "s/^[[:space:]]+|[[:space:]]+\$//g; s/^[\"']//; s/[\"']\$//")" || true
  fi
  printf '%s' "${value:-$fallback}"
}

SERVER_USER="$(env_get GPU_SSH_USER)"
SERVER_HOST="$(env_get GPU_SSH_HOST)"
SERVER_PORT="$(env_get GPU_SSH_PORT 22)"
REMOTE_DIR="$(env_get GPU_REMOTE_DIR '~/server_train')"
DATASET="data/detector_dataset/final-dataset-v12-train.json"
LOG_DIR="data/results/detector_v13_training"
MODEL_NAME="${MODEL_NAME:-qwen25-v13-14b-detector-final}"
TRAIN_LOGS="${TRAIN_LOGS:-train_v13_*.log}"

require_target() {
  if [[ -z "$SERVER_USER" || -z "$SERVER_HOST" ]]; then
    echo "Missing GPU_SSH_USER / GPU_SSH_HOST: copy .env.example to .env and fill in the GPU server SSH target." >&2
    exit 1
  fi
  TARGET="${SERVER_USER}@${SERVER_HOST}"
}

remote_service() {
  echo ">>> ${TARGET}:${SERVER_PORT}  service.sh $1"
  local tty=()
  [[ "$1" == "logs" ]] && tty=(-t)   # so Ctrl+C also stops the remote tail -f
  ssh ${tty[@]+"${tty[@]}"} -p "$SERVER_PORT" "$TARGET" "cd $REMOTE_DIR && bash service.sh $1"
}

deploy() {
  # Code and the dataset only; checkpoints, weights and secrets (.env) stay off the server copy.
  rsync -avz --progress -e "ssh -p $SERVER_PORT" \
    --exclude "__pycache__" --exclude "*.pyc" --exclude "*.log" --exclude "*.pid" \
    --exclude "checkpoint-*" --exclude "*.safetensors" --exclude "*.bin" --exclude ".env" \
    gpu_server/ "$TARGET:$REMOTE_DIR/"
  [[ -f "$DATASET" ]] && rsync -avz --progress -e "ssh -p $SERVER_PORT" "$DATASET" "$TARGET:$REMOTE_DIR/"
  local cfg="models/$MODEL_NAME/threshold_config.json"
  if [[ -f "$cfg" ]]; then
    rsync -avz -e "ssh -p $SERVER_PORT" "$cfg" "$TARGET:$REMOTE_DIR/$MODEL_NAME/" || true
  fi
  echo "Deployed. Restart the API to load new code: ./scripts/gpu_server.sh stop && ./scripts/gpu_server.sh start"
}

pull() {
  # Only the final adapter folder (~1 GB), never the intermediate checkpoint-* folders.
  mkdir -p "models/$MODEL_NAME" "$LOG_DIR"
  rsync -avz --progress -e "ssh -p $SERVER_PORT" --include="$TRAIN_LOGS" --exclude="*" \
    "$TARGET:$REMOTE_DIR/" "$LOG_DIR/"
  rsync -avz --progress -e "ssh -p $SERVER_PORT" \
    "$TARGET:$REMOTE_DIR/$MODEL_NAME/" "models/$MODEL_NAME/"
  echo "Adapter: models/$MODEL_NAME (read through E2E.config.DETECTOR_ADAPTER_DIR)"
}

case "${1:-}" in
  start | stop | status | logs) require_target; remote_service "$1" ;;
  deploy) require_target; deploy ;;
  pull) require_target; pull ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac

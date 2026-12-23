#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/.." && pwd)
prefix=${OCR_STACK_NAME:-paddle-vl18}
network="$prefix-net"
ocr="$prefix-ocr"
proxy="$prefix-litellm"
engine=${CONTAINER_ENGINE:-docker}

if [[ "${1:-}" == stop && $# == 1 ]]; then
    for container in "$proxy" "$ocr"; do
        if "$engine" container inspect "$container" >/dev/null 2>&1; then
            "$engine" rm -f "$container"
        fi
    done
    if "$engine" network inspect "$network" >/dev/null 2>&1; then
        "$engine" network rm "$network"
    fi
    exit
fi
if [[ "${1:-}" != start || $# != 2 ]]; then
    printf 'Usage: %s start MODEL_DIR | stop\n' "$0" >&2
    exit 2
fi
: "${LITELLM_MASTER_KEY:?Set and export LITELLM_MASTER_KEY}"
: "${PADDLE_OCR_ADAPTER_API_KEY:?Set and export PADDLE_OCR_ADAPTER_API_KEY}"
export LITELLM_MASTER_KEY PADDLE_OCR_ADAPTER_API_KEY
models=$(cd -- "$2" && pwd)
ocr_image=${OCR_IMAGE:-paddle-litellm-ocr:vl1.8-runtime-cu129}
proxy_image=${LITELLM_IMAGE:-litellm-paddle-handover:1.113.4}
"$engine" image inspect "$ocr_image" "$proxy_image" >/dev/null
for container in "$ocr" "$proxy"; do
    if "$engine" container inspect "$container" >/dev/null 2>&1; then
        printf 'Container already exists: %s\n' "$container" >&2
        exit 1
    fi
done

security_suffix=""
case "${OCR_SELINUX_LABEL:-}" in
    Z|z) security_suffix=",${OCR_SELINUX_LABEL}" ;;
    "") ;;
    *) printf 'OCR_SELINUX_LABEL must be z, Z or empty\n' >&2; exit 2 ;;
esac
test_mount=()
if [[ -n "${OCR_TEST_DIR:-}" ]]; then
    inputs=$(cd -- "$OCR_TEST_DIR" && pwd)
    test_mount=(--volume "$inputs:/inputs:ro$security_suffix")
fi
gpu=(--gpus "${OCR_GPU_SELECTION:-all}")
if [[ "$engine" == podman ]]; then
    gpu=(--device "${OCR_CDI_DEVICE:-nvidia.com/gpu=all}")
fi

"$engine" network create "$network" >/dev/null
created=()
cleanup() {
    for container in "${created[@]}"; do "$engine" rm -f "$container" >/dev/null 2>&1 || true; done
    "$engine" network rm "$network" >/dev/null 2>&1 || true
}
trap cleanup ERR
created+=("$ocr")
"$engine" run -d --pull=never --name "$ocr" --network "$network" \
    "${gpu[@]}" --shm-size 8g \
    --env "OCR_PROFILE=${OCR_PROFILE:-baseline}" \
    --env "OCR_TEXT_REPETITION_DETECTION=${OCR_TEXT_REPETITION_DETECTION:-0}" \
    --env "OCR_TRACE_CROPS=${OCR_TRACE_CROPS:-0}" \
    --env "OCR_FLASH_ATTENTION_VERSION=${OCR_FLASH_ATTENTION_VERSION:-auto}" \
    --env "PADDLE_STACK_VLLM_MAX_NUM_BATCHED_TOKENS=${OCR_MAX_BATCHED_TOKENS:-16384}" \
    --env PADDLE_OCR_ADAPTER_API_KEY --env OCR_ALLOW_REMOTE_URLS=false \
    --volume "$models:/home/paddleocr/.paddlex/official_models:ro$security_suffix" \
    "${test_mount[@]}" "$ocr_image" >/dev/null
created+=("$proxy")
"$engine" run -d --pull=never --name "$proxy" --network "$network" --network-alias litellm \
    -p "${OCR_LISTEN_IP:-127.0.0.1}:${OCR_PORT:-4000}:4000" \
    --env LITELLM_MASTER_KEY --env PADDLE_OCR_ADAPTER_API_KEY \
    --env "PADDLE_OCR_ADAPTER_BASE_URL=http://$ocr:8080" \
    --env LITELLM_LOCAL_MODEL_COST_MAP=True --env LITELLM_TELEMETRY=False \
    --volume "$root/litellm-1.113.4.yaml:/app/config.yaml:ro$security_suffix" \
    "$proxy_image" --config /app/config.yaml --host 0.0.0.0 --port 4000 >/dev/null
trap - ERR
printf 'Started %s and %s. OCR readiness: %s inspect --format "{{.State.Health.Status}}" %s\n' \
    "$ocr" "$proxy" "$engine" "$ocr"

#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
options=()
if [[ -n "${OCR_KV_CACHE_BYTES:-}" ]]; then
    options+=(--kv-cache-memory-bytes "$OCR_KV_CACHE_BYTES")
fi
if [[ "${OCR_BATCHED_ENCODER:-0}" == 1 ]]; then
    export PYTHONPATH="$root/vllm_plugin${PYTHONPATH:+:$PYTHONPATH}"
    options+=(--hf-overrides '{"architectures":["PaddleXVisionBatchedPaddleOCRVLForConditionalGeneration"]}')
fi
if [[ "${OCR_FLASH_ATTENTION_VERSION:-auto}" != auto ]]; then
    options+=(--attention-config "{\"flash_attn_version\":$OCR_FLASH_ATTENTION_VERSION}")
fi
exec /home/paddleocr/vllm-venv/bin/vllm "$@" "${options[@]}"

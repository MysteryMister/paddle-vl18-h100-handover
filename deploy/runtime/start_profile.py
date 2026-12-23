"""Configure the verified OCR stack and hand control to its supervisor."""

import os
from pathlib import Path
import re
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
PROFILES = {
    "baseline": (8, 16, False, None),
    "native64": (64, 64, False, 8 * 1024**3),
    "batched64": (64, 64, True, 8 * 1024**3),
    "batched128": (128, 128, True, 8 * 1024**3),
}
MODEL_FILES = (
    "PaddleOCR-VL-1.8/config.json",
    "PaddleOCR-VL-1.8/modeling_paddleocr_vl.py",
    "PP-DocLayoutV4/inference.json",
    "PP-DocLayoutV4/inference.pdiparams",
    "PP-LCNet_x1_0_doc_ori/inference.pdiparams",
)


def startup_environment(environment):
    env = dict(environment)
    profile = env.get("OCR_PROFILE", "baseline")
    if profile not in PROFILES:
        raise ValueError(f"OCR_PROFILE must be one of {', '.join(PROFILES)}")
    if env.get("OCR_TEXT_REPETITION_DETECTION", "0") not in {"0", "1"}:
        raise ValueError("OCR_TEXT_REPETITION_DETECTION must be 0 or 1")
    if env.get("OCR_TRACE_CROPS", "0") not in {"0", "1"}:
        raise ValueError("OCR_TRACE_CROPS must be 0 or 1")
    if env.get("OCR_FLASH_ATTENTION_VERSION", "auto") not in {"auto", "2", "3"}:
        raise ValueError("OCR_FLASH_ATTENTION_VERSION must be auto, 2 or 3")

    model_home = Path("/home/paddleocr/.paddlex/official_models")
    missing = [name for name in MODEL_FILES if not (model_home / name).is_file()]
    if not any((model_home / "PaddleOCR-VL-1.8").glob("*.safetensors")):
        missing.append("PaddleOCR-VL-1.8/*.safetensors")
    if missing:
        raise ValueError(f"Incomplete model mount at {model_home}: {', '.join(missing)}")

    concurrency, sequences, batched, kv_cache = PROFILES[profile]
    config_path = Path(env.get("PADDLE_STACK_PIPELINE_CONFIG", "/home/paddleocr/config/pipeline_config_vllm.yaml"))
    content, replacements = re.subn(
        r"(?m)^(      max_concurrency:) 8$", rf"\g<1> {concurrency}", config_path.read_text()
    )
    if replacements != 1:
        raise ValueError(f"Expected one max_concurrency setting in {config_path}")
    if concurrency != 8:
        with tempfile.NamedTemporaryFile(mode="w", prefix="ocr-pipeline-", suffix=".yaml", delete=False) as config:
            config.write(content)
            config_path = Path(config.name)

    env.update(
        PADDLE_STACK_PIPELINE_CONFIG=str(config_path),
        PADDLE_STACK_VLLM_MAX_NUM_SEQS=str(sequences),
        PADDLE_STACK_VLLM_MODEL_DIR=str(model_home / "PaddleOCR-VL-1.8"),
        PADDLE_STACK_VLLM_EXECUTABLE=str(ROOT / "vllm_entry.sh"),
        PADDLE_STACK_LAYOUT_EXECUTABLE=str(ROOT / "layout_entry.sh"),
        OCR_BATCHED_ENCODER="1" if batched else "0",
        OCR_KV_CACHE_BYTES=str(kv_cache) if kv_cache else "",
    )
    return env


def main():
    try:
        env = startup_environment(os.environ)
    except (OSError, ValueError) as error:
        raise SystemExit(f"OCR startup: {error}") from error
    print(
        f"OCR profile={env.get('OCR_PROFILE', 'baseline')} "
        f"max_num_seqs={env['PADDLE_STACK_VLLM_MAX_NUM_SEQS']} "
        f"batched_encoder={env['OCR_BATCHED_ENCODER']} "
        f"kv_cache_bytes={env['OCR_KV_CACHE_BYTES'] or 'auto'}",
        flush=True,
    )
    os.execve(sys.executable, (sys.executable, "-m", "paddle_litellm_ocr.stack_runtime"), env)


if __name__ == "__main__":
    main()

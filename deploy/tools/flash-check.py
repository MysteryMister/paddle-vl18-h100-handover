"""Report FA2/FA3 extension availability on the visible GPU for vLLM 0.19."""

import json

import torch
import vllm


def main():
    result = {"vllm": vllm.__version__, "torch": torch.__version__, "cuda": torch.version.cuda}
    if not torch.cuda.is_available():
        result["gpu"] = None
    else:
        result["gpu"] = torch.cuda.get_device_name()
        result["compute_capability"] = list(torch.cuda.get_device_capability())
        from vllm.vllm_flash_attn.flash_attn_interface import (
            fa_version_unsupported_reason,
            is_fa_version_supported,
        )

        for version in (2, 3):
            supported = is_fa_version_supported(version)
            result[f"flash_attn_{version}"] = {
                "available": supported,
                "reason": None if supported else fa_version_unsupported_reason(version),
            }
    print(json.dumps(result, indent=2))
    if result["gpu"] is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

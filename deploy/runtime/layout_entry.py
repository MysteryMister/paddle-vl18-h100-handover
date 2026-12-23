"""Add optional request-side repetition detection and numeric crop events."""

from concurrent.futures import Future
from functools import wraps
from itertools import count
import json
import os
import runpy
import time


REPETITION_DETECTION = {"min_pattern_size": 2, "max_pattern_size": 64, "min_count": 8}
_CROP_IDS = count()
TEXT_PROMPT = "OCR:"


def text_crop(messages):
    for message in messages:
        content = message.get("content")
        if content == TEXT_PROMPT:
            return True
        if isinstance(content, list) and any(
            part.get("type") == "text" and part.get("text") == TEXT_PROMPT
            for part in content if isinstance(part, dict)
        ):
            return True
    return False


def record_reply(result, crop_id, started, trace_all):
    choice = result.choices[0] if result.choices else None
    if choice is None:
        return
    reason = choice.finish_reason
    repetition = getattr(choice, "stop_reason", None) == "repetition_detected"
    if repetition:
        reason = "repetition"
    if trace_all or reason in {"length", "repetition"}:
        row = {
            "event": "crop_reply",
            "crop_id": crop_id,
            "request_started_unix": started,
            "reply_unix": time.time(),
            "finish_reason": reason,
            "completion_tokens": result.usage.completion_tokens if result.usage else None,
        }
        os.write(1, ("OCR_CROP " + json.dumps(row, separators=(",", ":")) + "\n").encode())


def wrap_chat_completion(original, *, enable_guard, trace_all):
    @wraps(original)
    def create_chat_completion(self, messages, *, return_future=False, **kwargs):
        if enable_guard and text_crop(messages):
            extra = dict(kwargs.get("extra_body") or {})
            extra.setdefault("repetition_detection", REPETITION_DETECTION)
            kwargs["extra_body"] = extra
        crop_id = next(_CROP_IDS)
        started = time.time()
        result = original(self, messages, return_future=return_future, **kwargs)
        if isinstance(result, Future):
            def log_when_done(future):
                if not future.cancelled() and future.exception() is None:
                    record_reply(future.result(), crop_id, started, trace_all)

            result.add_done_callback(log_when_done)
        else:
            record_reply(result, crop_id, started, trace_all)
        return result

    return create_chat_completion


def main():
    from paddlex.inference.models.common.genai import GenAIClient

    GenAIClient.create_chat_completion = wrap_chat_completion(
        GenAIClient.create_chat_completion,
        enable_guard=os.environ.get("OCR_TEXT_REPETITION_DETECTION") == "1",
        trace_all=os.environ.get("OCR_TRACE_CROPS") == "1",
    )
    runpy.run_path("/home/paddleocr/layout-venv/bin/paddlex", run_name="__main__")


if __name__ == "__main__":
    main()

"""Environment-backed service configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlparse


class ConfigurationError(ValueError):
    """Raised when an environment setting is invalid."""


DEFAULT_PADDLE_LAYOUT_PARSING_URL = "http://paddleocr-vl-api:8080/layout-parsing"
DEFAULT_SERVICE_MODEL_NAME = "paddleocr-vl-1.6"
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_MAX_DOCUMENT_BYTES = 50 * 1024 * 1024


def _read_bool(values: Mapping[str, str], name: str, default: bool) -> bool:
    raw_value = values.get(name)
    if raw_value is None:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be a boolean value")


def _read_positive_float(values: Mapping[str, str], name: str, default: float) -> float:
    raw_value = values.get(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be a number") from error
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero")
    return value


def _read_positive_int(values: Mapping[str, str], name: str, default: int) -> int:
    raw_value = values.get(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ConfigurationError(f"{name} must be an integer") from error
    if value <= 0:
        raise ConfigurationError(f"{name} must be greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings for one compatibility-service process."""

    paddle_layout_parsing_url: str = DEFAULT_PADDLE_LAYOUT_PARSING_URL
    service_model_name: str = DEFAULT_SERVICE_MODEL_NAME
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_document_bytes: int = DEFAULT_MAX_DOCUMENT_BYTES
    allow_remote_urls: bool = True
    api_key: str | None = None
    use_doc_orientation_classify: bool = True
    use_doc_unwarping: bool = False
    use_layout_detection: bool = True

    def __post_init__(self) -> None:
        parsed_url = urlparse(self.paddle_layout_parsing_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ConfigurationError(
                "PADDLE_LAYOUT_PARSING_URL must be an absolute HTTP(S) URL"
            )
        if not self.service_model_name.strip():
            raise ConfigurationError("OCR_SERVICE_MODEL_NAME must not be empty")
        if self.request_timeout_seconds <= 0:
            raise ConfigurationError(
                "PADDLE_REQUEST_TIMEOUT_SECONDS must be greater than zero"
            )
        if self.max_document_bytes <= 0:
            raise ConfigurationError("OCR_MAX_DOCUMENT_BYTES must be greater than zero")
        if self.api_key is not None and not self.api_key:
            raise ConfigurationError(
                "PADDLE_OCR_ADAPTER_API_KEY must be non-empty when set"
            )

    @classmethod
    def from_env(cls, values: Mapping[str, str] | None = None) -> Settings:
        environment = os.environ if values is None else values
        return cls(
            paddle_layout_parsing_url=environment.get(
                "PADDLE_LAYOUT_PARSING_URL",
                DEFAULT_PADDLE_LAYOUT_PARSING_URL,
            ),
            service_model_name=environment.get(
                "OCR_SERVICE_MODEL_NAME", DEFAULT_SERVICE_MODEL_NAME
            ),
            request_timeout_seconds=_read_positive_float(
                environment,
                "PADDLE_REQUEST_TIMEOUT_SECONDS",
                DEFAULT_REQUEST_TIMEOUT_SECONDS,
            ),
            max_document_bytes=_read_positive_int(
                environment,
                "OCR_MAX_DOCUMENT_BYTES",
                DEFAULT_MAX_DOCUMENT_BYTES,
            ),
            allow_remote_urls=_read_bool(environment, "OCR_ALLOW_REMOTE_URLS", True),
            api_key=environment.get("PADDLE_OCR_ADAPTER_API_KEY"),
            use_doc_orientation_classify=_read_bool(
                environment, "PADDLE_USE_DOC_ORIENTATION_CLASSIFY", True
            ),
            use_doc_unwarping=_read_bool(
                environment, "PADDLE_USE_DOC_UNWARPING", False
            ),
            use_layout_detection=_read_bool(
                environment, "PADDLE_USE_LAYOUT_DETECTION", True
            ),
        )

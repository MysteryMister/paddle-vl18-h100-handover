"""Parsing for the Mistral-compatible OCR request contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


class ContractError(ValueError):
    """A client request does not satisfy the supported OCR contract."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_request",
        param: str | None = None,
        status_code: int = 400,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.param = param
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class OCRRequest:
    model: str
    document: dict[str, str]
    pages: tuple[int, ...] | None
    include_image_base64: bool
    image_limit: int | None
    image_min_size: int | None
    table_format: Literal["markdown", "html"]
    include_blocks: bool


def _optional_bool(data: dict[str, Any], name: str, default: bool) -> bool:
    value = data.get(name, default)
    if not isinstance(value, bool):
        raise ContractError(
            f"{name} must be a boolean", code="invalid_parameter", param=name
        )
    return value


def _optional_positive_int(data: dict[str, Any], name: str) -> int | None:
    value = data.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractError(
            f"{name} must be a positive integer",
            code="invalid_parameter",
            param=name,
        )
    return value


def _parse_pages(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ContractError(
            "pages must be a non-empty array of zero-based page indexes",
            code="invalid_parameter",
            param="pages",
        )
    pages: list[int] = []
    for page in value:
        if isinstance(page, bool) or not isinstance(page, int) or page < 0:
            raise ContractError(
                "pages must contain only non-negative integers",
                code="invalid_parameter",
                param="pages",
            )
        if page not in pages:
            pages.append(page)
    return tuple(pages)


def _parse_document(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ContractError(
            "document must be an object",
            code="invalid_document",
            param="document",
        )
    document_type = value.get("type")
    if document_type not in {"document_url", "image_url"}:
        raise ContractError(
            "document.type must be 'document_url' or 'image_url'",
            code="invalid_document_type",
            param="document.type",
        )
    url_field = str(document_type)
    url = value.get(url_field)
    if not isinstance(url, str) or not url.strip():
        raise ContractError(
            f"document.{url_field} must be a non-empty string",
            code="invalid_document",
            param=f"document.{url_field}",
        )
    return {"type": str(document_type), url_field: url}


def parse_ocr_request(value: Any) -> OCRRequest:
    if not isinstance(value, dict):
        raise ContractError("The request body must be a JSON object")

    model = value.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ContractError(
            "model must be a non-empty string",
            code="model_required",
            param="model",
        )

    table_format = value.get("table_format", "markdown")
    if table_format not in {"markdown", "html"}:
        raise ContractError(
            "table_format must be 'markdown' or 'html'",
            code="invalid_parameter",
            param="table_format",
        )

    return OCRRequest(
        model=model,
        document=_parse_document(value.get("document")),
        pages=_parse_pages(value.get("pages")),
        include_image_base64=_optional_bool(value, "include_image_base64", False),
        image_limit=_optional_positive_int(value, "image_limit"),
        image_min_size=_optional_positive_int(value, "image_min_size"),
        table_format=table_format,
        include_blocks=_optional_bool(value, "include_blocks", False),
    )


def error_body(error: ContractError) -> dict[str, object]:
    return {
        "object": "error",
        "message": str(error),
        "type": "invalid_request_error",
        "param": error.param,
        "code": error.code,
    }

"""Validate LiteLLM OCR documents and map them to Paddle inputs."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

from paddle_litellm_ocr.contracts import ContractError


@dataclass(frozen=True, slots=True)
class ResolvedDocument:
    paddle_file: str
    file_type: int | None
    byte_length: int | None
    mime_type: str | None


def _file_type(mime_type: str | None, document_type: str, url: str) -> int | None:
    if mime_type == "application/pdf":
        return 0
    if mime_type is not None and mime_type.startswith("image/"):
        return 1
    if document_type == "image_url":
        return 1
    suffix = PurePosixPath(urlparse(url).path).suffix.lower()
    if suffix == ".pdf":
        return 0
    if suffix in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".tif", ".tiff", ".bmp"}:
        return 1
    return None


def _decode_data_url(url: str, *, max_document_bytes: int) -> ResolvedDocument:
    if "," not in url:
        raise ContractError(
            "The document data URL is malformed",
            code="invalid_document_encoding",
            param="document",
        )
    metadata, encoded = url[5:].split(",", 1)
    metadata_parts = metadata.split(";")
    mime_type = metadata_parts[0].lower()
    if mime_type != "application/pdf" and not mime_type.startswith("image/"):
        raise ContractError(
            "Only PDF and image data URLs are supported",
            code="unsupported_media_type",
            param="document",
        )
    if "base64" not in {part.lower() for part in metadata_parts[1:]}:
        raise ContractError(
            "The document data URL must use base64 encoding",
            code="invalid_document_encoding",
            param="document",
        )
    try:
        raw_document = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ContractError(
            "The document contains invalid base64 data",
            code="invalid_document_encoding",
            param="document",
        ) from error
    if not raw_document:
        raise ContractError(
            "The document must not be empty",
            code="empty_document",
            param="document",
        )
    if len(raw_document) > max_document_bytes:
        raise ContractError(
            f"The decoded document exceeds the {max_document_bytes}-byte limit",
            code="document_too_large",
            param="document",
            status_code=413,
        )
    return ResolvedDocument(
        paddle_file=base64.b64encode(raw_document).decode("ascii"),
        file_type=0 if mime_type == "application/pdf" else 1,
        byte_length=len(raw_document),
        mime_type=mime_type,
    )


def resolve_document(
    document: dict[str, str],
    *,
    max_document_bytes: int,
    allow_remote_urls: bool,
) -> ResolvedDocument:
    document_type = document["type"]
    url = document[document_type]
    if url.startswith("data:"):
        return _decode_data_url(url, max_document_bytes=max_document_bytes)

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ContractError(
            "Document URLs must be HTTP(S) URLs or base64 data URLs",
            code="unsupported_document_url",
            param=f"document.{document_type}",
        )
    if not allow_remote_urls:
        raise ContractError(
            "Remote document URLs are disabled by this deployment",
            code="remote_urls_disabled",
            param=f"document.{document_type}",
        )
    return ResolvedDocument(
        paddle_file=url,
        file_type=_file_type(None, document_type, url),
        byte_length=None,
        mime_type=None,
    )

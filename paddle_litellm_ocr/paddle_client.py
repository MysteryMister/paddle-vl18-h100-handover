"""Client for PaddleOCR-VL's full `/layout-parsing` service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from paddle_litellm_ocr.config import Settings
from paddle_litellm_ocr.document_input import ResolvedDocument


class PaddleServiceError(RuntimeError):
    """Paddle failed or returned a response that cannot satisfy the contract."""

    def __init__(self, message: str, *, code: str, status_code: int) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class PaddlePage:
    markdown: str
    markdown_images: dict[str, str]
    pruned_result: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PaddleResult:
    pages: tuple[PaddlePage, ...]
    data_info: dict[str, Any]


class PaddleClient(Protocol):
    async def parse_document(
        self, document: ResolvedDocument, *, include_images: bool
    ) -> PaddleResult: ...


class PaddleLayoutClient:
    def __init__(
        self, settings: Settings, *, http_client: httpx.AsyncClient | None = None
    ) -> None:
        self._settings = settings
        self._client = http_client or httpx.AsyncClient(
            timeout=settings.request_timeout_seconds
        )
        self._owns_client = http_client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def parse_document(
        self, document: ResolvedDocument, *, include_images: bool
    ) -> PaddleResult:
        body: dict[str, object] = {
            "file": document.paddle_file,
            "useDocOrientationClassify": self._settings.use_doc_orientation_classify,
            "useDocUnwarping": self._settings.use_doc_unwarping,
            "useLayoutDetection": self._settings.use_layout_detection,
            "restructurePages": False,
            "returnMarkdownImages": include_images,
            "visualize": False,
        }
        if document.file_type is not None:
            body["fileType"] = document.file_type

        try:
            response = await self._client.post(
                self._settings.paddle_layout_parsing_url, json=body
            )
        except httpx.TimeoutException as error:
            raise PaddleServiceError(
                "PaddleOCR-VL timed out while parsing the document",
                code="paddle_timeout",
                status_code=504,
            ) from error
        except httpx.RequestError as error:
            raise PaddleServiceError(
                "PaddleOCR-VL could not be reached",
                code="paddle_unavailable",
                status_code=502,
            ) from error

        if response.status_code < 200 or response.status_code >= 300:
            raise PaddleServiceError(
                f"PaddleOCR-VL returned HTTP {response.status_code}",
                code="paddle_http_error",
                status_code=502,
            )
        try:
            payload = response.json()
        except ValueError as error:
            raise PaddleServiceError(
                "PaddleOCR-VL returned invalid JSON",
                code="paddle_invalid_response",
                status_code=502,
            ) from error
        return _parse_paddle_response(payload)


def _invalid_response(message: str) -> PaddleServiceError:
    return PaddleServiceError(message, code="paddle_invalid_response", status_code=502)


def _parse_paddle_response(payload: Any) -> PaddleResult:
    if not isinstance(payload, dict):
        raise _invalid_response("PaddleOCR-VL returned a non-object response")
    error_code = payload.get("errorCode")
    if error_code not in {None, 0}:
        error_message = payload.get("errorMsg")
        detail = error_message if isinstance(error_message, str) else "unknown error"
        raise PaddleServiceError(
            f"PaddleOCR-VL rejected the document: {detail}",
            code="paddle_processing_error",
            status_code=502,
        )
    result = payload.get("result")
    if not isinstance(result, dict):
        raise _invalid_response("PaddleOCR-VL response is missing result")
    raw_pages = result.get("layoutParsingResults")
    if not isinstance(raw_pages, list) or not raw_pages:
        raise _invalid_response("PaddleOCR-VL response is missing layoutParsingResults")

    pages: list[PaddlePage] = []
    for raw_page in raw_pages:
        if not isinstance(raw_page, dict):
            raise _invalid_response("PaddleOCR-VL returned an invalid page result")
        raw_markdown = raw_page.get("markdown")
        if not isinstance(raw_markdown, dict):
            raise _invalid_response("PaddleOCR-VL page is missing markdown")
        markdown = raw_markdown.get("text")
        if not isinstance(markdown, str):
            raise _invalid_response("PaddleOCR-VL page markdown is not text")
        raw_images = raw_markdown.get("images")
        if raw_images is None:
            images: dict[str, str] = {}
        elif isinstance(raw_images, dict) and all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_images.items()
        ):
            images = dict(raw_images)
        else:
            raise _invalid_response("PaddleOCR-VL page images are invalid")
        raw_pruned_result = raw_page.get("prunedResult", {})
        if not isinstance(raw_pruned_result, dict):
            raise _invalid_response("PaddleOCR-VL prunedResult is invalid")
        pages.append(
            PaddlePage(
                markdown=markdown,
                markdown_images=images,
                pruned_result=raw_pruned_result,
            )
        )

    data_info = result.get("dataInfo", {})
    if not isinstance(data_info, dict):
        data_info = {}
    return PaddleResult(pages=tuple(pages), data_info=data_info)

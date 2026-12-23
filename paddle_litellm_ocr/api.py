"""FastAPI application exposing a Mistral-compatible OCR provider."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from paddle_litellm_ocr.config import Settings
from paddle_litellm_ocr.contracts import (
    ContractError,
    error_body,
    parse_ocr_request,
)
from paddle_litellm_ocr.document_input import resolve_document
from paddle_litellm_ocr.mapping import build_ocr_response
from paddle_litellm_ocr.paddle_client import (
    PaddleClient,
    PaddleLayoutClient,
    PaddleServiceError,
)


def _service_error_body(error: PaddleServiceError) -> dict[str, object]:
    return {
        "object": "error",
        "message": str(error),
        "type": "upstream_error",
        "param": None,
        "code": error.code,
    }


def _authorize(request: Request, settings: Settings) -> None:
    if settings.api_key is None:
        return
    authorization = request.headers.get("authorization", "")
    scheme, separator, token = authorization.partition(" ")
    if (
        not separator
        or scheme.lower() != "bearer"
        or not hmac.compare_digest(token, settings.api_key)
    ):
        raise ContractError(
            "Invalid or missing bearer token",
            code="invalid_api_key",
            status_code=401,
        )


def create_app(
    *,
    settings: Settings | None = None,
    paddle_client: PaddleClient | None = None,
) -> FastAPI:
    resolved_settings = settings or Settings.from_env()
    resolved_client = paddle_client or PaddleLayoutClient(resolved_settings)
    owns_client = paddle_client is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        if owns_client and isinstance(resolved_client, PaddleLayoutClient):
            await resolved_client.aclose()

    app = FastAPI(
        title="Paddle LiteLLM OCR Adapter",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/ocr")
    async def ocr(request: Request) -> JSONResponse:
        try:
            _authorize(request, resolved_settings)
            try:
                raw_request: Any = await request.json()
            except ValueError as error:
                raise ContractError(
                    "The request body must contain valid JSON",
                    code="invalid_json",
                ) from error
            parsed_request = parse_ocr_request(raw_request)
            document = resolve_document(
                parsed_request.document,
                max_document_bytes=resolved_settings.max_document_bytes,
                allow_remote_urls=resolved_settings.allow_remote_urls,
            )
            paddle_result = await resolved_client.parse_document(
                document,
                include_images=parsed_request.include_image_base64,
            )
            return JSONResponse(
                build_ocr_response(
                    parsed_request,
                    document,
                    paddle_result,
                    service_model_name=resolved_settings.service_model_name,
                )
            )
        except ContractError as error:
            return JSONResponse(error_body(error), status_code=error.status_code)
        except PaddleServiceError as error:
            return JSONResponse(
                _service_error_body(error), status_code=error.status_code
            )

    return app


app = create_app()

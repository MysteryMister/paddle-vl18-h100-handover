"""Map Paddle page results to LiteLLM's Mistral-standard OCR response."""

from __future__ import annotations

from typing import Any

from paddle_litellm_ocr.contracts import OCRRequest
from paddle_litellm_ocr.document_input import ResolvedDocument
from paddle_litellm_ocr.paddle_client import PaddlePage, PaddleResult
from paddle_litellm_ocr.tables import normalize_tables


def _dimensions(pruned_result: dict[str, Any]) -> dict[str, int] | None:
    width = pruned_result.get("width")
    height = pruned_result.get("height")
    dimensions: dict[str, int] = {}
    if isinstance(width, int) and not isinstance(width, bool) and width > 0:
        dimensions["width"] = width
    if isinstance(height, int) and not isinstance(height, bool) and height > 0:
        dimensions["height"] = height
    return dimensions or None


def _images(page: PaddlePage, request: OCRRequest) -> list[dict[str, str]]:
    if not request.include_image_base64:
        return []
    items = list(page.markdown_images.items())
    if request.image_limit is not None:
        items = items[: request.image_limit]
    images: list[dict[str, str]] = []
    for image_id, value in items:
        image: dict[str, str] = {"id": image_id}
        if value.startswith(("http://", "https://")):
            image["image_url"] = value
        else:
            image["image_base64"] = value
        images.append(image)
    return images


def _raw_blocks(pruned_result: dict[str, Any]) -> list[dict[str, Any]]:
    for field in ("parsing_res_list", "parsingResList"):
        value = pruned_result.get(field)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _block_value(block: dict[str, Any], snake: str, camel: str) -> Any:
    return block.get(snake, block.get(camel))


def _blocks(page: PaddlePage, request: OCRRequest) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for fallback_id, raw_block in enumerate(_raw_blocks(page.pruned_result)):
        label = _block_value(raw_block, "block_label", "blockLabel")
        content = _block_value(raw_block, "block_content", "blockContent")
        block: dict[str, Any] = {
            "id": _block_value(raw_block, "block_id", "blockId")
            if _block_value(raw_block, "block_id", "blockId") is not None
            else fallback_id,
            "type": label if isinstance(label, str) else "unknown",
            "content": normalize_tables(content, request.table_format)
            if isinstance(content, str)
            else "",
        }
        bbox = _block_value(raw_block, "block_bbox", "blockBbox")
        if isinstance(bbox, list):
            block["bbox"] = bbox
        order = _block_value(raw_block, "block_order", "blockOrder")
        if isinstance(order, int) and not isinstance(order, bool):
            block["order"] = order
        blocks.append(block)
    return blocks


def _tables(blocks: list[dict[str, Any]], table_format: str) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    for block in blocks:
        if block["type"] != "table":
            continue
        table: dict[str, Any] = {
            "id": f"table-{len(tables)}",
            "format": table_format,
            "content": block["content"],
        }
        if "bbox" in block:
            table["bbox"] = block["bbox"]
        tables.append(table)
    return tables


def build_ocr_response(
    request: OCRRequest,
    document: ResolvedDocument,
    paddle_result: PaddleResult,
    *,
    service_model_name: str,
) -> dict[str, object]:
    requested_pages = set(request.pages) if request.pages is not None else None
    pages: list[dict[str, object]] = []
    for page_index, paddle_page in enumerate(paddle_result.pages):
        if requested_pages is not None and page_index not in requested_pages:
            continue
        all_blocks = _blocks(paddle_page, request)
        page: dict[str, object] = {
            "index": page_index,
            "markdown": normalize_tables(paddle_page.markdown, request.table_format),
            "images": _images(paddle_page, request),
        }
        dimensions = _dimensions(paddle_page.pruned_result)
        if dimensions is not None:
            page["dimensions"] = dimensions
        tables = _tables(all_blocks, request.table_format)
        if tables:
            page["tables"] = tables
        if request.include_blocks:
            page["blocks"] = all_blocks
        pages.append(page)

    usage_info: dict[str, object] = {"pages_processed": len(pages)}
    if document.byte_length is not None:
        usage_info["doc_size_bytes"] = document.byte_length
    return {
        "pages": pages,
        "model": service_model_name,
        "document_annotation": None,
        "usage_info": usage_info,
        "object": "ocr",
    }

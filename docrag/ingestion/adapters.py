"""Adapt parser content_list blocks into DocumentElement.

Downstream Graph / retrieval / citation should not care whether a block came
from MinerU or Docling.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from docrag.ingestion.fields import (
    bbox_from_unknown,
    normalize_caption,
    page_from_content_item,
    table_body_from_item,
)
from docrag.ingestion.schema import ContentType, DocumentElement


def _section_path(content_list: list[dict[str, Any]], current_index: int) -> str:
    heading_chain: list[tuple[int, str]] = []
    for item in content_list[:current_index]:
        if not isinstance(item, dict) or item.get("type", "text") != "text":
            continue
        text = str(item.get("text", "") or "").strip()
        if not text:
            continue
        try:
            level = int(item.get("text_level", 0) or 0)
        except (TypeError, ValueError):
            continue
        if level <= 0:
            continue
        while heading_chain and heading_chain[-1][0] >= level:
            heading_chain.pop()
        heading_chain.append((level, text))
    return " > ".join(text for _, text in heading_chain)


def _neighbor_text(
    content_list: list[dict[str, Any]], current_index: int, window_size: int = 3
) -> str:
    start = max(0, current_index - window_size)
    end = min(len(content_list), current_index + window_size + 1)
    parts: list[str] = []
    for pos in range(start, end):
        if pos == current_index:
            continue
        item = content_list[pos]
        if not isinstance(item, dict) or item.get("type", "text") != "text":
            continue
        text = str(item.get("text", "") or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def _item_content_and_caption(item: dict[str, Any]) -> tuple[ContentType, str, str, Optional[str]]:
    raw_type = str(item.get("type", "text") or "text")
    try:
        content_type = ContentType.from_raw(raw_type)
    except ValueError:
        content_type = ContentType.TEXT

    img_path = item.get("img_path") or item.get("table_img_path") or None
    if img_path == "":
        img_path = None

    if content_type is ContentType.IMAGE:
        caption = normalize_caption(
            item.get("image_caption", item.get("img_caption", item.get("caption", "")))
        )
        return content_type, "", caption, img_path
    if content_type is ContentType.TABLE:
        caption = normalize_caption(
            item.get("table_caption", item.get("caption", ""))
        )
        return content_type, table_body_from_item(item), caption, img_path
    if content_type is ContentType.FORMULA:
        latex = str(item.get("latex") or item.get("equation") or "").strip()
        description = str(item.get("text") or "").strip()
        if latex:
            caption = description if description and description != latex else ""
            return content_type, latex, caption, img_path
        return content_type, description, "", img_path
    return content_type, str(item.get("text", "") or ""), "", img_path


def adapt_content_list(
    content_list: Iterable[dict[str, Any]],
    *,
    document_id: str,
    source_path: str,
    parser: str,
) -> list[DocumentElement]:
    """Convert a parser content_list into normalized DocumentElement rows."""
    items = [item for item in content_list if isinstance(item, dict)]
    elements: list[DocumentElement] = []

    for index, item in enumerate(items):
        content_type, content, caption, img_path = _item_content_and_caption(item)
        if content_type is ContentType.TEXT and not content.strip():
            continue
        if (
            content_type is ContentType.IMAGE
            and not caption
            and not img_path
        ):
            continue

        metadata = {
            "content_list_index": index,
            "parser_type": item.get("type"),
            "text_level": item.get("text_level"),
            "text_format": item.get("text_format"),
            "footnote": normalize_caption(
                item.get("image_footnote")
                or item.get("table_footnote")
                or item.get("img_footnote")
            ),
        }
        elements.append(
            DocumentElement(
                document_id=document_id,
                source_path=source_path,
                parser=parser,
                content_type=content_type,
                content=content,
                caption=caption,
                ordinal=index,
                page=page_from_content_item(item),
                section=_section_path(items, index),
                bounding_box=bbox_from_unknown(item.get("bbox")),
                img_path=img_path,
                neighbors=_neighbor_text(items, index),
                metadata=metadata,
            )
        )
    return elements

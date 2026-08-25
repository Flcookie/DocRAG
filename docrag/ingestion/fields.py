"""Shared field parsers for MinerU / Docling / PaddleOCR content_list items."""

from __future__ import annotations

from typing import Any, Optional

from docrag.ingestion.schema import BoundingBox, page_from_zero_based


def normalize_caption(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return " ".join(parts)
    if isinstance(value, dict):
        for key in ("text", "orig", "caption"):
            if key in value and str(value[key]).strip():
                return str(value[key]).strip()
        return ""
    text = str(value).strip()
    return text


def format_table_body(table_body: Any) -> str:
    if isinstance(table_body, str):
        return table_body
    if isinstance(table_body, list):
        if not table_body:
            return ""
        if all(isinstance(row, (list, tuple)) for row in table_body):
            rendered_rows = [
                "| " + " | ".join(str(cell) for cell in row) + " |"
                for row in table_body
            ]
            if rendered_rows:
                column_count = max(len(row) for row in table_body)
                separator = "| " + " | ".join(["---"] * column_count) + " |"
                rendered_rows.insert(1, separator)
            return "\n".join(rendered_rows)
        return "\n".join(str(row) for row in table_body)
    if table_body in (None, ""):
        return ""
    return str(table_body)


def table_body_from_item(item: dict[str, Any]) -> str:
    if item.get("table_body") not in (None, ""):
        return format_table_body(item.get("table_body"))
    if item.get("table_data") not in (None, ""):
        return format_table_body(item.get("table_data"))
    return format_table_body(item.get("text", ""))


def formula_text_from_item(item: dict[str, Any]) -> str:
    for key in ("latex", "equation", "text"):
        value = str(item.get(key, "") or "").strip()
        if value:
            return value
    return ""


def bbox_from_unknown(value: Any) -> Optional[BoundingBox]:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, (list, tuple)) and len(value) >= 4:
            return BoundingBox(
                float(value[0]), float(value[1]), float(value[2]), float(value[3])
            )
        if isinstance(value, dict):
            if all(key in value for key in ("x0", "y0", "x1", "y1")):
                return BoundingBox(
                    float(value["x0"]),
                    float(value["y0"]),
                    float(value["x1"]),
                    float(value["y1"]),
                )
            if all(key in value for key in ("l", "t", "r", "b")):
                return BoundingBox(
                    float(value["l"]),
                    float(value["t"]),
                    float(value["r"]),
                    float(value["b"]),
                )
    except (TypeError, ValueError):
        return None
    return None


def page_from_content_item(item: dict[str, Any]) -> Optional[int]:
    """Convert 0-based content_list page_idx to 1-based page, or None.

    Missing/invalid values stay None. Never default to 0 (which would fake page 1).
    """
    if "page_idx" not in item or item.get("page_idx") is None:
        return None
    try:
        page_idx = int(item["page_idx"])
    except (TypeError, ValueError):
        return None
    if page_idx < 0:
        return None
    return page_from_zero_based(page_idx)

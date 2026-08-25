"""Extract real page/bbox from Docling block provenance.

content_list uses 0-based page_idx. Docling page_no is 1-based.
Never invent a page from block counters such as cnt // 10.
"""

from __future__ import annotations

from typing import Any, Optional


def bbox_as_list(raw: Any) -> Optional[list[float]]:
    if raw is None:
        return None
    try:
        if isinstance(raw, (list, tuple)) and len(raw) >= 4:
            return [float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])]
        if isinstance(raw, dict):
            if all(key in raw for key in ("l", "t", "r", "b")):
                return [
                    float(raw["l"]),
                    float(raw["t"]),
                    float(raw["r"]),
                    float(raw["b"]),
                ]
            if all(key in raw for key in ("x0", "y0", "x1", "y1")):
                return [
                    float(raw["x0"]),
                    float(raw["y0"]),
                    float(raw["x1"]),
                    float(raw["y1"]),
                ]
    except (TypeError, ValueError):
        return None
    return None


def page_idx_and_bbox_from_docling_block(
    block: Any,
) -> tuple[Optional[int], Optional[list[float]]]:
    if not isinstance(block, dict):
        return None, None

    page_no: Any = None
    bbox_raw: Any = None
    prov = block.get("prov") or block.get("provenance")
    if isinstance(prov, dict):
        prov = [prov]
    if isinstance(prov, list) and prov:
        first = prov[0] if isinstance(prov[0], dict) else {}
        page_no = first.get("page_no", first.get("page"))
        bbox_raw = first.get("bbox")

    if page_no is None:
        page_no = block.get("page_no", block.get("page"))
    if bbox_raw is None:
        bbox_raw = block.get("bbox")

    page_idx: Optional[int] = None
    if page_no is not None:
        try:
            parsed = int(page_no)
        except (TypeError, ValueError):
            parsed = None
        if parsed is not None:
            if parsed >= 1:
                page_idx = parsed - 1
            elif parsed == 0:
                page_idx = 0

    return page_idx, bbox_as_list(bbox_raw)


def attach_docling_location(item: dict[str, Any], block: Any) -> dict[str, Any]:
    page_idx, bbox = page_idx_and_bbox_from_docling_block(block)
    item["page_idx"] = page_idx
    if bbox is not None:
        item["bbox"] = bbox
    return item

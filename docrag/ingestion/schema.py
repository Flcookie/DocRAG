"""Canonical document elements for DocRAG ingestion.

Downstream retrieval, rerank, context, and citation all hang off this schema.
Parsers (MinerU / Docling / PaddleOCR) must adapt into DocumentElement and
must not invent page numbers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ContentType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"

    @classmethod
    def from_raw(cls, value: str) -> "ContentType":
        raw = (value or "text").strip().lower()
        if raw == "equation":
            raw = "formula"
        try:
            return cls(raw)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported content_type {value!r}. "
                "Expected text, table, image, formula (equation is accepted as formula)."
            ) from exc


@dataclass(frozen=True)
class BoundingBox:
    x0: float
    y0: float
    x1: float
    y1: float

    def as_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


def hash_content(content: str) -> str:
    return hashlib.sha256((content or "").encode("utf-8")).hexdigest()


def compute_element_id(
    document_id: str,
    page: Optional[int],
    content_type: ContentType | str,
    ordinal: int,
    content_hash: str,
) -> str:
    """Stable element id. Same inputs must always yield the same id."""
    ctype = (
        content_type.value if isinstance(content_type, ContentType) else str(content_type)
    )
    payload = f"{document_id}|{page}|{ctype}|{ordinal}|{content_hash}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"el-{digest}"


def page_from_zero_based(page_idx: Optional[int]) -> Optional[int]:
    """Convert parser 0-based page_idx to 1-based page, or None if unknown.

    Never invent a page from block counters such as ``cnt // 10``.
    """
    if page_idx is None:
        return None
    if not isinstance(page_idx, int):
        raise TypeError(f"page_idx must be int or None, got {type(page_idx).__name__}")
    if page_idx < 0:
        return None
    return page_idx + 1


@dataclass
class DocumentElement:
    document_id: str
    source_path: str
    parser: str
    content_type: ContentType
    content: str
    ordinal: int
    element_id: str = ""
    page: Optional[int] = None
    section: str = ""
    parent_id: Optional[str] = None
    bounding_box: Optional[BoundingBox] = None
    img_path: Optional[str] = None
    neighbors: str = ""
    caption: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id is required")
        if not isinstance(self.content_type, ContentType):
            self.content_type = ContentType.from_raw(str(self.content_type))
        if self.page is not None:
            if not isinstance(self.page, int) or self.page < 1:
                raise ValueError(
                    f"page must be 1-based or None, got {self.page!r}. "
                    "Do not store 0-based page_idx or forged values such as cnt//10."
                )
        if self.ordinal < 0:
            raise ValueError("ordinal must be >= 0")
        if not self.element_id:
            self.element_id = compute_element_id(
                self.document_id,
                self.page,
                self.content_type,
                self.ordinal,
                hash_content(self.content),
            )

    @property
    def content_hash(self) -> str:
        return hash_content(self.content)

    def caption_or_content(self) -> str:
        """Text view used by caption-embedding retrieval and BGE."""
        if self.content_type == ContentType.IMAGE:
            return (self.caption or "").strip()
        if self.content_type == ContentType.TABLE:
            parts = [self.caption.strip(), self.content.strip()]
            return "\n".join(part for part in parts if part)
        if self.content_type == ContentType.FORMULA:
            parts = [self.caption.strip(), self.content.strip()]
            return "\n".join(part for part in parts if part)
        return self.content.strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_id": self.element_id,
            "document_id": self.document_id,
            "source_path": self.source_path,
            "parser": self.parser,
            "content_type": self.content_type.value,
            "content": self.content,
            "ordinal": self.ordinal,
            "page": self.page,
            "section": self.section,
            "parent_id": self.parent_id,
            "bounding_box": self.bounding_box.as_list() if self.bounding_box else None,
            "img_path": self.img_path,
            "neighbors": self.neighbors,
            "caption": self.caption,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentElement":
        bbox_raw = data.get("bounding_box")
        bbox = None
        if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) >= 4:
            bbox = BoundingBox(
                float(bbox_raw[0]),
                float(bbox_raw[1]),
                float(bbox_raw[2]),
                float(bbox_raw[3]),
            )
        return cls(
            document_id=str(data.get("document_id", "")),
            source_path=str(data.get("source_path", "")),
            parser=str(data.get("parser", "")),
            content_type=ContentType.from_raw(str(data.get("content_type", "text"))),
            content=str(data.get("content", "") or ""),
            ordinal=int(data.get("ordinal", 0) or 0),
            element_id=str(data.get("element_id", "") or ""),
            page=data.get("page"),
            section=str(data.get("section", "") or ""),
            parent_id=data.get("parent_id"),
            bounding_box=bbox,
            img_path=data.get("img_path"),
            neighbors=str(data.get("neighbors", "") or ""),
            caption=str(data.get("caption", "") or ""),
            metadata=dict(data.get("metadata") or {}),
        )

    def caption_or_content(self) -> str:
        """Text view used by caption-embedding retrieval and BGE."""
        if self.content_type == ContentType.IMAGE:
            return (self.caption or "").strip()
        if self.content_type == ContentType.TABLE:
            parts = [self.caption.strip(), self.content.strip()]
            return "\n".join(part for part in parts if part)
        if self.content_type == ContentType.FORMULA:
            parts = [self.caption.strip(), self.content.strip()]
            return "\n".join(part for part in parts if part)
        return self.content.strip()

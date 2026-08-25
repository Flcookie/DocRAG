"""Retrieval contracts: query routing and unified candidates.

BGE is a text cross-encoder. Candidates must expose ``rerank_text`` and must
never pass raw images into the reranker.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from docrag.ingestion.schema import ContentType, DocumentElement


ALLOWED_ROUTES = frozenset({"text_hybrid", "graph", "multimodal"})
ALLOWED_PRIMARY = frozenset(
    {"fact", "table_qa", "relation", "multimodal", "formula", "multi_hop"}
)
GRAPH_MODALITIES = frozenset({"graph_entity", "graph_relation"})
ALLOWED_MODALITIES = frozenset(
    {
        "text",
        "table",
        "image",
        "formula",
        "graph_entity",
        "graph_relation",
    }
)

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff")


def looks_like_image_ref(value: str) -> bool:
    """True when a string is a path/URL, not caption text for BGE."""
    text = (value or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if lowered.startswith(("http://", "https://", "data:image", "file:")):
        return True
    if lowered.endswith(_IMAGE_SUFFIXES):
        return True
    return False


def build_rerank_text(
    *,
    modality: str,
    content: str = "",
    caption: str = "",
    entity_name: str = "",
    entity_description: str = "",
    relation: str = "",
    latex: str = "",
) -> str:
    """Build the text-only view consumed by BGE.

    Image pixels / paths are rejected. Graph nodes use descriptions.
    """
    modality = (modality or "").strip().lower()
    if modality == "text":
        text = (content or "").strip()
    elif modality == "table":
        text = "\n".join(part for part in (caption.strip(), content.strip()) if part)
    elif modality == "image":
        text = (caption or "").strip()
        if not text:
            raise ValueError(
                "image candidate requires caption/description for rerank_text; "
                "do not pass img_path or raw pixels to BGE"
            )
        if looks_like_image_ref(text):
            raise ValueError(
                "image rerank_text looks like a file path or URL; "
                "BGE needs a VLM caption, not the original image"
            )
    elif modality == "formula":
        text = "\n".join(
            part for part in (caption.strip(), latex.strip(), content.strip()) if part
        )
    elif modality == "graph_entity":
        text = " ".join(
            part for part in (entity_name.strip(), entity_description.strip()) if part
        )
    elif modality == "graph_relation":
        text = " ".join(
            part
            for part in (relation.strip(), entity_description.strip(), content.strip())
            if part
        )
    else:
        raise ValueError(f"Unsupported modality for rerank_text: {modality!r}")

    if not text:
        raise ValueError(f"{modality} rerank_text is empty")
    return text


def rerank_text_from_element(element: DocumentElement) -> str:
    return build_rerank_text(
        modality=element.content_type.value,
        content=element.content,
        caption=element.caption,
        latex=element.content if element.content_type == ContentType.FORMULA else "",
    )


@dataclass
class QueryIntent:
    """Multi-route selection. ``routes`` is a list, never a single exclusive enum."""

    primary: str
    routes: list[str]
    hints: dict[str, Any] = field(default_factory=dict)
    light_mode: str = "naive"
    need_vlm: bool = False
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.routes, str):
            raise TypeError(
                "routes must be a list such as ['graph', 'text_hybrid'], "
                "not a single exclusive route string"
            )
        if not isinstance(self.routes, list) or not self.routes:
            raise ValueError("routes must be a non-empty list")
        normalized = []
        for route in self.routes:
            route = str(route).strip().lower()
            if route not in ALLOWED_ROUTES:
                raise ValueError(
                    f"Unknown route {route!r}. Allowed: {sorted(ALLOWED_ROUTES)}"
                )
            if route not in normalized:
                normalized.append(route)
        self.routes = normalized
        self.primary = str(self.primary).strip().lower()
        if self.primary not in ALLOWED_PRIMARY:
            raise ValueError(
                f"Unknown primary {self.primary!r}. Allowed: {sorted(ALLOWED_PRIMARY)}"
            )
        if not isinstance(self.need_vlm, bool):
            self.need_vlm = bool(self.need_vlm)

    def uses(self, route: str) -> bool:
        return route in self.routes


@dataclass
class Candidate:
    candidate_id: str
    content: str
    rerank_text: str
    modality: str
    retrieval_path: str
    retrieval_score: float = 0.0
    ranks: dict[str, int] = field(default_factory=dict)
    element_id: Optional[str] = None
    source_element_ids: list[str] = field(default_factory=list)
    document_id: Optional[str] = None
    page: Optional[int] = None
    section: str = ""
    bounding_box: Optional[list[float]] = None
    content_type: Optional[str] = None
    source: str = ""
    img_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.modality = (self.modality or "").strip().lower()
        if self.modality not in ALLOWED_MODALITIES:
            raise ValueError(f"Unsupported modality {self.modality!r}")
        self.rerank_text = (self.rerank_text or "").strip()
        if not self.rerank_text:
            raise ValueError("Candidate.rerank_text is required for BGE")
        if self.modality == "image" and looks_like_image_ref(self.rerank_text):
            raise ValueError(
                "image Candidate.rerank_text must be a caption, not img_path or pixels"
            )
        if self.element_id and self.element_id not in self.source_element_ids:
            self.source_element_ids = [self.element_id, *self.source_element_ids]

    @property
    def citation_ready(self) -> bool:
        """Graph nodes without element lineage can be retrieved but not cited."""
        if self.modality in GRAPH_MODALITIES:
            return bool(self.source_element_ids) and bool(self.element_id)
        return bool(self.element_id)

    @classmethod
    def from_element(
        cls,
        element: DocumentElement,
        *,
        retrieval_path: str,
        retrieval_score: float = 0.0,
        ranks: Optional[dict[str, int]] = None,
        candidate_id: Optional[str] = None,
    ) -> "Candidate":
        bbox = element.bounding_box.as_list() if element.bounding_box else None
        return cls(
            candidate_id=candidate_id or f"cand-{element.element_id}-{retrieval_path}",
            content=element.content,
            rerank_text=rerank_text_from_element(element),
            modality=element.content_type.value,
            retrieval_path=retrieval_path,
            retrieval_score=retrieval_score,
            ranks=ranks or {},
            element_id=element.element_id,
            source_element_ids=[element.element_id],
            document_id=element.document_id,
            page=element.page,
            section=element.section,
            bounding_box=bbox,
            content_type=element.content_type.value,
            source=element.source_path,
            img_path=element.img_path,
        )

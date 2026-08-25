"""Answer grounding contracts.

Retrieved evidence and answer citations are different things.
Citation Accuracy must score ``citations`` (the [S*] markers), not Top-K retrieved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from docrag.retrieval.schema import Candidate


@dataclass
class RetrievedItem:
    candidate_id: str
    retrieval_path: str
    element_id: Optional[str] = None
    modality: str = ""


@dataclass
class Citation:
    marker: str
    element_id: str
    document_id: str = ""
    source: str = ""
    page: Optional[int] = None
    section: str = ""
    content_type: str = ""
    bounding_box: Optional[list[float]] = None
    snippet: str = ""
    retrieval_path: str = ""

    def __post_init__(self) -> None:
        if not self.marker:
            raise ValueError("citation marker is required, e.g. S1")
        if not self.element_id:
            raise ValueError(
                "citation requires element_id so it can return to the original document; "
                "graph entity names alone are not citable"
            )


@dataclass
class GroundedAnswer:
    answer: str
    retrieved: list[RetrievedItem] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    query_analysis: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    token_cost: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.answer

    def add_retrieved(self, candidate: Candidate) -> None:
        self.retrieved.append(
            RetrievedItem(
                candidate_id=candidate.candidate_id,
                retrieval_path=candidate.retrieval_path,
                element_id=candidate.element_id,
                modality=candidate.modality,
            )
        )

    def cite_candidate(self, candidate: Candidate, marker: str) -> Citation:
        """Map an answer [S*] marker back to a DocumentElement.

        Graph candidates without lineage are rejected here, not silently cited.
        """
        if not candidate.citation_ready:
            raise ValueError(
                f"candidate {candidate.candidate_id!r} is not citation-ready; "
                "graph nodes need source_element_ids → page/bbox"
            )
        citation = Citation(
            marker=marker,
            element_id=candidate.element_id or "",
            document_id=candidate.document_id or "",
            source=candidate.source,
            page=candidate.page,
            section=candidate.section,
            content_type=candidate.content_type or candidate.modality,
            bounding_box=candidate.bounding_box,
            snippet=(candidate.rerank_text or candidate.content)[:500],
            retrieval_path=candidate.retrieval_path,
        )
        self.citations.append(citation)
        return citation

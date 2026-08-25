"""Attach DocumentElement lineage onto LightRAG-style chunk and graph records.

Graph entities are not original pages. They can be retrieved, but they may only
enter answer citations after ``source_element_ids`` resolve through ElementStore.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, Optional

from docrag.ingestion.element_store import ElementLocation, ElementStore
from docrag.ingestion.schema import DocumentElement

if TYPE_CHECKING:
    from docrag.retrieval.schema import Candidate

GRAPH_MODALITIES = frozenset({"graph_entity", "graph_relation"})


def attach_chunk_lineage(
    chunk: dict[str, Any], element: DocumentElement
) -> dict[str, Any]:
    """Write locator fields onto a text/multimodal chunk dict."""
    chunk["element_id"] = element.element_id
    chunk["full_doc_id"] = element.document_id
    chunk["file_path"] = element.source_path
    chunk["page"] = element.page
    chunk["section"] = element.section
    chunk["content_type"] = element.content_type.value
    chunk["bounding_box"] = (
        element.bounding_box.as_list() if element.bounding_box else None
    )
    if element.img_path:
        chunk["img_path"] = element.img_path
    return chunk


def attach_graph_lineage(
    node: dict[str, Any],
    source_elements: Iterable[DocumentElement],
) -> dict[str, Any]:
    """Bind a graph entity/relation to the original DocumentElements it came from."""
    elements = list(source_elements)
    source_ids = [element.element_id for element in elements if element.element_id]
    node["source_element_ids"] = source_ids
    if not elements:
        node.pop("element_id", None)
        return node
    primary = elements[0]
    node["element_id"] = primary.element_id
    node["full_doc_id"] = primary.document_id
    node["file_path"] = primary.source_path
    node["page"] = primary.page
    node["section"] = primary.section
    node["content_type"] = primary.content_type.value
    node["bounding_box"] = (
        primary.bounding_box.as_list() if primary.bounding_box else None
    )
    return node


def is_citation_ready_node(node: dict[str, Any]) -> bool:
    modality = str(node.get("modality") or node.get("entity_type") or "")
    if modality in GRAPH_MODALITIES or node.get("source_element_ids") is not None:
        return bool(node.get("source_element_ids")) and bool(node.get("element_id"))
    return bool(node.get("element_id"))


def locate_candidate(
    store: ElementStore, candidate: "Candidate"
) -> Optional[ElementLocation]:
    """Resolve a retrieved candidate to an original page/bbox.

    Graph candidates without lineage return None even if retrieval succeeded.
    """
    if not candidate.citation_ready:
        return None
    location = store.locate(candidate.element_id or "")
    if location is not None:
        return location
    for source_id in candidate.source_element_ids:
        location = store.locate(source_id)
        if location is not None:
            return location
    return None

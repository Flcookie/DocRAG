"""Persist DocumentElement records so retrieval and citation can return to the page.

Graph entities are not original document elements. Chunks and graph nodes must
keep ``element_id`` / ``source_element_ids`` that resolve through this store.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from docrag.ingestion.schema import DocumentElement

_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(document_id: str) -> str:
    cleaned = _SAFE_ID.sub("_", document_id.strip()) or "document"
    return cleaned[:120]


@dataclass(frozen=True)
class ElementLocation:
    """Citation-facing locator for an original document element."""

    element_id: str
    document_id: str
    source_path: str
    page: Optional[int]
    section: str
    content_type: str
    bounding_box: Optional[list[float]]
    img_path: Optional[str] = None

    @classmethod
    def from_element(cls, element: DocumentElement) -> "ElementLocation":
        return cls(
            element_id=element.element_id,
            document_id=element.document_id,
            source_path=element.source_path,
            page=element.page,
            section=element.section,
            content_type=element.content_type.value,
            bounding_box=element.bounding_box.as_list()
            if element.bounding_box
            else None,
            img_path=element.img_path,
        )


class ElementStore:
    """JSON element store keyed by ``element_id``.

    Layout::

        root/
          index.json
          docs/<document_id>.json
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.docs_dir = self.root / "docs"
        self.index_path = self.root / "index.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self._elements: dict[str, DocumentElement] = {}
        self._doc_to_ids: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        self._elements.clear()
        self._doc_to_ids.clear()
        if not self.docs_dir.exists():
            return
        for path in sorted(self.docs_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            records = payload.get(
                "elements", payload if isinstance(payload, list) else []
            )
            for raw in records:
                if not isinstance(raw, dict):
                    continue
                element = DocumentElement.from_dict(raw)
                self._remember(element)

    def _remember(self, element: DocumentElement) -> None:
        self._elements[element.element_id] = element
        ids = self._doc_to_ids.setdefault(element.document_id, [])
        if element.element_id not in ids:
            ids.append(element.element_id)

    def _write_index(self) -> None:
        index = {
            element_id: {
                "document_id": element.document_id,
                "page": element.page,
                "content_type": element.content_type.value,
            }
            for element_id, element in self._elements.items()
        }
        self.index_path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _write_document(self, document_id: str) -> None:
        elements = [
            self._elements[eid] for eid in self._doc_to_ids.get(document_id, [])
        ]
        path = self.docs_dir / f"{_safe_filename(document_id)}.json"
        payload = {
            "document_id": document_id,
            "elements": [element.to_dict() for element in elements],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def upsert(self, elements: Iterable[DocumentElement]) -> list[DocumentElement]:
        """Replace stored elements for each document_id present in this batch."""
        incoming = list(elements)
        touched_docs = {element.document_id for element in incoming}
        for document_id in touched_docs:
            for element_id in list(self._doc_to_ids.get(document_id, [])):
                self._elements.pop(element_id, None)
            self._doc_to_ids[document_id] = []
        stored: list[DocumentElement] = []
        for element in incoming:
            self._remember(element)
            stored.append(element)
        for document_id in touched_docs:
            self._write_document(document_id)
        self._write_index()
        return stored

    def get(self, element_id: str) -> Optional[DocumentElement]:
        return self._elements.get(element_id)

    def locate(self, element_id: str) -> Optional[ElementLocation]:
        element = self.get(element_id)
        if element is None:
            return None
        return ElementLocation.from_element(element)

    def list_for_document(self, document_id: str) -> list[DocumentElement]:
        return [
            self._elements[element_id]
            for element_id in self._doc_to_ids.get(document_id, [])
            if element_id in self._elements
        ]

    def __len__(self) -> int:
        return len(self._elements)

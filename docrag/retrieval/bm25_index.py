"""Sparse BM25 index over DocumentElement text views.

Dense and BM25 must share the same ``element_id`` space. Image pixels are not
indexed; tables/images/formulas contribute caption_or_content() only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from docrag.ingestion.schema import DocumentElement
from docrag.retrieval.schema import Candidate
from docrag.retrieval.tokenize import tokenize


@dataclass
class _IndexedDoc:
    element: DocumentElement
    tokens: list[str]
    length: int


class BM25Index:
    """In-process BM25 Okapi index keyed by DocumentElement.element_id."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: list[_IndexedDoc] = []
        self._by_element: dict[str, int] = {}
        self._doc_to_ids: dict[str, list[str]] = {}
        self._df: dict[str, int] = {}
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self.avgdl = 0.0

    def __len__(self) -> int:
        return len(self._docs)

    def upsert(self, elements: Iterable[DocumentElement]) -> list[str]:
        """Index elements, replacing any previous rows for the same document_id."""
        incoming = list(elements)
        touched = {element.document_id for element in incoming}
        keep: list[_IndexedDoc] = []
        for doc in self._docs:
            if doc.element.document_id not in touched:
                keep.append(doc)
        self._docs = keep
        indexed_ids: list[str] = []
        for element in incoming:
            text = element.caption_or_content()
            tokens = tokenize(text)
            if not tokens:
                continue
            self._docs.append(
                _IndexedDoc(element=element, tokens=tokens, length=len(tokens))
            )
            indexed_ids.append(element.element_id)
        self._rebuild()
        return indexed_ids

    def search(self, query: str, top_k: int = 20) -> list[Candidate]:
        query_tokens = tokenize(query)
        if not query_tokens or not self._docs or top_k <= 0:
            return []
        scores = [0.0] * len(self._docs)
        avgdl = self.avgdl or 1.0
        n_docs = len(self._docs)
        for term in set(query_tokens):
            posting = self._postings.get(term)
            if not posting:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_index, tf in posting:
                length = self._docs[doc_index].length or 1
                denom = tf + self.k1 * (1.0 - self.b + self.b * length / avgdl)
                scores[doc_index] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(
            ((score, index) for index, score in enumerate(scores) if score > 0),
            reverse=True,
        )
        results: list[Candidate] = []
        for rank, (score, index) in enumerate(ranked[:top_k], start=1):
            results.append(
                Candidate.from_element(
                    self._docs[index].element,
                    retrieval_path="bm25",
                    retrieval_score=float(score),
                    ranks={"bm25": rank},
                )
            )
        return results

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "elements": [doc.element.to_dict() for doc in self._docs],
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls(k1=float(payload.get("k1", 1.5)), b=float(payload.get("b", 0.75)))
        elements = [
            DocumentElement.from_dict(raw)
            for raw in payload.get("elements", [])
            if isinstance(raw, dict)
        ]
        index.upsert(elements)
        return index

    def _rebuild(self) -> None:
        self._by_element = {}
        self._doc_to_ids = {}
        self._df = {}
        self._postings = {}
        total_len = 0
        for index, doc in enumerate(self._docs):
            self._by_element[doc.element.element_id] = index
            self._doc_to_ids.setdefault(doc.element.document_id, []).append(
                doc.element.element_id
            )
            total_len += doc.length
            tf: dict[str, int] = {}
            for token in doc.tokens:
                tf[token] = tf.get(token, 0) + 1
            for term, count in tf.items():
                self._df[term] = self._df.get(term, 0) + 1
                self._postings.setdefault(term, []).append((index, count))
        self.avgdl = (total_len / len(self._docs)) if self._docs else 0.0

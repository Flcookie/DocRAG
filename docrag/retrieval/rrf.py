"""Reciprocal Rank Fusion for the Text Branch only.

RRF merges Dense and BM25 rankings that share ``element_id``. Graph and
multimodal candidates must not enter this function; they go to the candidate
pool with their own ``retrieval_path``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping

from docrag.retrieval.schema import Candidate


RRF_K = 60
TEXT_RANK_PATHS = frozenset({"dense", "bm25"})
_FORBIDDEN_PATHS = frozenset({"graph", "multimodal", "rrf_text"})


def rrf_score(ranks: Mapping[str, int], *, k: int = RRF_K) -> float:
    """score = Σ 1 / (k + rank_i) over Dense/BM25 ranks only."""
    if k <= 0:
        raise ValueError("RRF k must be a positive integer")
    total = 0.0
    for path, rank in ranks.items():
        if path not in TEXT_RANK_PATHS:
            continue
        if not isinstance(rank, int) or rank < 1:
            raise ValueError(f"ranks[{path!r}] must be a 1-based int, got {rank!r}")
        total += 1.0 / (k + rank)
    return total


def fuse_text_ranks(
    dense: Iterable[Candidate] = (),
    bm25: Iterable[Candidate] = (),
    *,
    k: int = RRF_K,
    top_k: int = 30,
) -> list[Candidate]:
    """Fuse Dense + BM25 lists that share DocumentElement ids.

    Output ``retrieval_path`` is ``rrf_text``. Original 1-based ranks stay in
    ``Candidate.ranks`` so ablation can still separate the two legs.
    """
    if top_k <= 0:
        return []

    merged: dict[str, Candidate] = {}
    _ingest(merged, dense, path="dense")
    _ingest(merged, bm25, path="bm25")

    scored: list[tuple[float, str, Candidate]] = []
    for element_id, candidate in merged.items():
        score = rrf_score(candidate.ranks, k=k)
        scored.append((score, element_id, candidate))

    scored.sort(key=lambda item: (-item[0], item[1]))
    fused: list[Candidate] = []
    for rank, (score, _, candidate) in enumerate(scored[:top_k], start=1):
        fused.append(
            replace(
                candidate,
                retrieval_path="rrf_text",
                retrieval_score=score,
                candidate_id=f"cand-{candidate.element_id}-rrf_text",
                metadata={
                    **candidate.metadata,
                    "rrf_k": k,
                    "rrf_rank": rank,
                },
            )
        )
    return fused


def _ingest(
    merged: dict[str, Candidate],
    candidates: Iterable[Candidate],
    *,
    path: str,
) -> None:
    for position, candidate in enumerate(candidates, start=1):
        _validate_text_candidate(candidate, expected_path=path)
        element_id = candidate.element_id
        if not element_id:
            raise ValueError(
                "Text Branch RRF requires element_id so Dense and BM25 can align"
            )
        rank = _rank_for(candidate, path, fallback=position)
        incoming = replace(
            candidate,
            ranks={
                **{
                    key: value
                    for key, value in candidate.ranks.items()
                    if key in TEXT_RANK_PATHS
                },
                path: rank,
            },
        )
        existing = merged.get(element_id)
        merged[element_id] = (
            incoming if existing is None else _merge(existing, incoming)
        )


def _validate_text_candidate(candidate: Candidate, *, expected_path: str) -> None:
    retrieval_path = (candidate.retrieval_path or "").strip().lower()
    if retrieval_path in _FORBIDDEN_PATHS:
        raise ValueError(
            "RRF only fuses Dense + BM25; "
            f"got retrieval_path={candidate.retrieval_path!r}. "
            "Graph and multimodal candidates skip RRF and enter the pool directly."
        )
    if retrieval_path and retrieval_path != expected_path:
        raise ValueError(
            f"{expected_path} list received retrieval_path={candidate.retrieval_path!r}"
        )


def _rank_for(candidate: Candidate, path: str, *, fallback: int) -> int:
    rank = candidate.ranks.get(path)
    if rank is None:
        return fallback
    if not isinstance(rank, int) or rank < 1:
        raise ValueError(f"ranks[{path!r}] must be a 1-based int, got {rank!r}")
    return rank


def _merge(left: Candidate, right: Candidate) -> Candidate:
    ranks: dict[str, int] = {}
    for source in (left, right):
        for path, rank in source.ranks.items():
            if path not in TEXT_RANK_PATHS:
                continue
            if path not in ranks or rank < ranks[path]:
                ranks[path] = rank
    base = left if "dense" in left.ranks else right
    other = right if base is left else left
    source_ids: list[str] = []
    for value in (*base.source_element_ids, *other.source_element_ids):
        if value and value not in source_ids:
            source_ids.append(value)
    return replace(
        base,
        ranks=ranks,
        page=base.page if base.page is not None else other.page,
        section=base.section or other.section,
        bounding_box=base.bounding_box or other.bounding_box,
        source=base.source or other.source,
        img_path=base.img_path or other.img_path,
        source_element_ids=source_ids,
        metadata={**other.metadata, **base.metadata},
    )

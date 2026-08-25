"""Tests for Text Branch RRF (Dense + BM25 only)."""

import pytest

from docrag import BM25Index, Candidate, ContentType, DocumentElement, fuse_text_ranks
from docrag.retrieval.rrf import RRF_K, rrf_score


def _element(content: str, **kwargs) -> DocumentElement:
    defaults = dict(
        document_id="doc-manual",
        source_path="technical_manual.pdf",
        parser="mineru",
        content_type=ContentType.TEXT,
        content=content,
        ordinal=0,
        page=12,
    )
    defaults.update(kwargs)
    return DocumentElement(**defaults)


def _cand(element: DocumentElement, path: str, rank: int) -> Candidate:
    return Candidate.from_element(
        element,
        retrieval_path=path,
        retrieval_score=1.0 / rank,
        ranks={path: rank},
    )


class TestRrfScore:
    def test_uses_standard_k_and_ignores_non_text_ranks(self):
        score = rrf_score({"dense": 1, "bm25": 2, "graph": 1}, k=RRF_K)
        assert score == pytest.approx(1 / 61 + 1 / 62)


class TestFuseTextRanks:
    def test_shared_element_beats_single_list_hit(self):
        both = _element("额定功率 120kW，型号 XYZ-9000。", ordinal=0, page=8)
        dense_only = _element("本章介绍语义相近的功率规格概述。", ordinal=1, page=3)
        fused = fuse_text_ranks(
            dense=[_cand(both, "dense", 1), _cand(dense_only, "dense", 2)],
            bm25=[_cand(both, "bm25", 1)],
        )
        assert fused[0].element_id == both.element_id
        assert fused[0].retrieval_path == "rrf_text"
        assert fused[0].ranks == {"dense": 1, "bm25": 1}
        assert fused[0].retrieval_score == pytest.approx(2 / 61)
        assert fused[1].element_id == dense_only.element_id
        assert fused[1].ranks == {"dense": 2}
        assert fused[0].page == 8

    def test_aligns_on_element_id_from_bm25_index(self):
        clause = _element("应符合 GB/T 18488.1 第 5.2 条。", ordinal=0, page=8)
        prose = _element("公司发展历史与企业文化。", ordinal=1, page=2)
        index = BM25Index()
        index.upsert([prose, clause])
        bm25_hits = index.search("GB/T 18488.1 第 5.2 条", top_k=5)
        dense_hits = [
            _cand(prose, "dense", 1),
            _cand(clause, "dense", 10),
        ]
        fused = fuse_text_ranks(dense=dense_hits, bm25=bm25_hits)
        assert fused[0].element_id == clause.element_id
        assert fused[0].ranks["bm25"] == 1
        assert fused[0].ranks["dense"] == 10

    def test_rejects_graph_and_multimodal_paths(self):
        text = _cand(_element("正文"), "dense", 1)
        graph = Candidate(
            candidate_id="g1",
            content="产品X",
            rerank_text="产品X 额定功率",
            modality="graph_entity",
            retrieval_path="graph",
            element_id=text.element_id,
        )
        with pytest.raises(ValueError, match="Dense \\+ BM25"):
            fuse_text_ranks(dense=[graph], bm25=[])

        image = Candidate.from_element(
            DocumentElement(
                document_id="doc-1",
                source_path="manual.pdf",
                parser="mineru",
                content_type=ContentType.IMAGE,
                content="",
                caption="电机结构示意图",
                img_path="images/motor.png",
                ordinal=0,
                page=4,
            ),
            retrieval_path="multimodal",
        )
        with pytest.raises(ValueError, match="Dense \\+ BM25"):
            fuse_text_ranks(dense=[text], bm25=[image])

    def test_table_text_view_can_enter_text_rrf(self):
        table = DocumentElement(
            document_id="doc-1",
            source_path="manual.pdf",
            parser="mineru",
            content_type=ContentType.TABLE,
            content="| 型号 | 功率 |\n| XYZ-9000 | 120kW |",
            caption="额定参数表",
            ordinal=0,
            page=9,
        )
        fused = fuse_text_ranks(
            dense=[_cand(table, "dense", 3)],
            bm25=[_cand(table, "bm25", 1)],
            top_k=5,
        )
        assert len(fused) == 1
        assert fused[0].modality == "table"
        assert fused[0].retrieval_path == "rrf_text"
        assert fused[0].page == 9

    def test_requires_element_id(self):
        orphan = Candidate(
            candidate_id="no-el",
            content="无定位文本",
            rerank_text="无定位文本",
            modality="text",
            retrieval_path="dense",
        )
        with pytest.raises(ValueError, match="element_id"):
            fuse_text_ranks(dense=[orphan], bm25=[])

    def test_top_k_and_empty_inputs(self):
        items = [
            _cand(_element(f"chunk {i}", ordinal=i, page=i + 1), "dense", i + 1)
            for i in range(5)
        ]
        assert fuse_text_ranks(dense=items, bm25=[], top_k=2)[0].ranks["dense"] == 1
        assert len(fuse_text_ranks(dense=items, bm25=[], top_k=2)) == 2
        assert fuse_text_ranks(dense=[], bm25=[], top_k=10) == []
        assert fuse_text_ranks(dense=items, bm25=[], top_k=0) == []

    def test_duplicate_in_one_list_keeps_best_rank(self):
        target = _element("条款 5.2", ordinal=0)
        fused = fuse_text_ranks(
            dense=[_cand(target, "dense", 8), _cand(target, "dense", 2)],
            bm25=[_cand(target, "bm25", 4)],
        )
        assert fused[0].ranks == {"dense": 2, "bm25": 4}
        assert fused[0].retrieval_score == pytest.approx(1 / 62 + 1 / 64)

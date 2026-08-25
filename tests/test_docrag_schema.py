"""Tests for DocRAG Step 1 data contracts.

Covers the three design patches that must exist before retrieval work:
- BGE only reranks rerank_text (never raw images)
- Graph nodes need DocumentElement lineage to be citable
- Query routes are a list, not an exclusive single path
"""

import pytest

from docrag import (
    Candidate,
    Citation,
    ContentType,
    DocumentElement,
    GroundedAnswer,
    QueryIntent,
    build_rerank_text,
)
from docrag.ingestion.schema import (
    BoundingBox,
    compute_element_id,
    hash_content,
    page_from_zero_based,
)


def _text_element(**kwargs) -> DocumentElement:
    defaults = dict(
        document_id="doc-manual",
        source_path="technical_manual.pdf",
        parser="mineru",
        content_type=ContentType.TEXT,
        content="XXX 产品最大功率为 120kW。",
        ordinal=3,
        page=12,
        section="3.2 技术规格",
    )
    defaults.update(kwargs)
    return DocumentElement(**defaults)


class TestDocumentElement:
    def test_element_id_is_stable(self):
        first = _text_element()
        second = _text_element()
        assert first.element_id == second.element_id
        assert first.element_id.startswith("el-")

    def test_element_id_changes_with_page(self):
        page_12 = _text_element(page=12)
        page_13 = _text_element(page=13)
        assert page_12.element_id != page_13.element_id

    def test_explicit_element_id_is_kept(self):
        element = _text_element(element_id="el-custom")
        assert element.element_id == "el-custom"

    def test_page_must_be_one_based(self):
        with pytest.raises(ValueError, match="1-based"):
            _text_element(page=0)

    def test_missing_page_is_allowed(self):
        element = _text_element(page=None)
        assert element.page is None
        assert element.element_id

    def test_equation_alias_becomes_formula(self):
        element = DocumentElement(
            document_id="doc-1",
            source_path="paper.pdf",
            parser="mineru",
            content_type="equation",
            content=r"E = mc^2",
            ordinal=0,
            page=3,
        )
        assert element.content_type is ContentType.FORMULA

    def test_zero_based_page_helper_does_not_forge_values(self):
        assert page_from_zero_based(0) == 1
        assert page_from_zero_based(11) == 12
        assert page_from_zero_based(None) is None
        assert page_from_zero_based(-1) is None

    def test_compute_element_id_matches_factory(self):
        element = _text_element()
        expected = compute_element_id(
            element.document_id,
            element.page,
            element.content_type,
            element.ordinal,
            hash_content(element.content),
        )
        assert element.element_id == expected

    def test_bbox_roundtrip(self):
        element = _text_element(bounding_box=BoundingBox(120, 340, 890, 720))
        assert element.bounding_box.as_list() == [120, 340, 890, 720]


class TestRerankText:
    def test_text_uses_body(self):
        assert build_rerank_text(modality="text", content="营收 12 亿") == "营收 12 亿"

    def test_table_uses_markdown_and_caption(self):
        text = build_rerank_text(
            modality="table",
            caption="Table 3",
            content="| power | 120kW |",
        )
        assert "Table 3" in text
        assert "120kW" in text

    def test_image_requires_caption(self):
        with pytest.raises(ValueError, match="caption"):
            build_rerank_text(modality="image", content="/tmp/figure.png")

    def test_image_rejects_path_as_caption(self):
        with pytest.raises(ValueError, match="file path"):
            build_rerank_text(modality="image", caption="C:/data/figure.png")

    def test_image_accepts_vlm_caption(self):
        text = build_rerank_text(
            modality="image",
            caption="Figure 4: 功率随负载上升的曲线",
        )
        assert "功率随负载上升" in text

    def test_graph_entity_uses_description(self):
        text = build_rerank_text(
            modality="graph_entity",
            entity_name="产品X",
            entity_description="额定功率 120kW",
        )
        assert "产品X" in text
        assert "120kW" in text

    def test_candidate_from_image_element_uses_caption(self):
        image = DocumentElement(
            document_id="doc-1",
            source_path="annual_report.pdf",
            parser="mineru",
            content_type=ContentType.IMAGE,
            content="",
            caption="Figure 4 performance trend",
            img_path="/abs/path/figure_4.png",
            ordinal=7,
            page=17,
        )
        candidate = Candidate.from_element(image, retrieval_path="multimodal")
        assert candidate.rerank_text == "Figure 4 performance trend"
        assert candidate.img_path.endswith("figure_4.png")
        assert candidate.rerank_text != candidate.img_path

    def test_candidate_rejects_image_path_rerank_text(self):
        with pytest.raises(ValueError, match="caption"):
            Candidate(
                candidate_id="c1",
                content="ignored",
                rerank_text="/tmp/figure.png",
                modality="image",
                retrieval_path="multimodal",
                element_id="el-1",
            )


class TestQueryIntent:
    def test_routes_are_a_list(self):
        intent = QueryIntent(
            primary="relation",
            routes=["graph", "text_hybrid"],
        )
        assert intent.uses("graph")
        assert intent.uses("text_hybrid")
        assert not intent.uses("multimodal")
        assert intent.need_vlm is False

    def test_rejects_exclusive_string_route(self):
        with pytest.raises(TypeError, match="list"):
            QueryIntent(primary="relation", routes="graph")

    def test_need_vlm_is_independent_of_routes(self):
        intent = QueryIntent(
            primary="multimodal",
            routes=["multimodal", "text_hybrid"],
            need_vlm=True,
        )
        assert intent.need_vlm is True
        assert intent.routes == ["multimodal", "text_hybrid"]

    def test_unknown_route_is_rejected(self):
        with pytest.raises(ValueError, match="Unknown route"):
            QueryIntent(primary="fact", routes=["magic"])


class TestGraphLineageAndCitation:
    def test_text_candidate_is_citation_ready(self):
        candidate = Candidate.from_element(
            _text_element(), retrieval_path="rrf_text", retrieval_score=0.8
        )
        assert candidate.citation_ready is True
        assert candidate.source_element_ids == [candidate.element_id]

    def test_graph_without_lineage_can_be_retrieved_but_not_cited(self):
        node = Candidate(
            candidate_id="g1",
            content="产品X 影响 产品Y",
            rerank_text="产品X 影响 产品Y",
            modality="graph_entity",
            retrieval_path="graph",
        )
        assert node.citation_ready is False

        answer = GroundedAnswer(answer="because of supply chain")
        answer.add_retrieved(node)
        assert len(answer.retrieved) == 1

        with pytest.raises(ValueError, match="citation-ready"):
            answer.cite_candidate(node, "S1")
        assert answer.citations == []

    def test_graph_with_source_element_can_cite_page(self):
        element = _text_element(page=12)
        node = Candidate(
            candidate_id="g2",
            content="额定功率实体",
            rerank_text="额定功率 120kW",
            modality="graph_entity",
            retrieval_path="graph",
            element_id=element.element_id,
            source_element_ids=[element.element_id],
            document_id=element.document_id,
            page=element.page,
            source=element.source_path,
            content_type="text",
        )
        answer = GroundedAnswer(answer="最大功率为 120kW。")
        answer.add_retrieved(node)
        citation = answer.cite_candidate(node, "S1")
        assert citation.page == 12
        assert citation.element_id == element.element_id
        assert citation.marker == "S1"

    def test_citation_accuracy_uses_answer_citations_not_retrieved(self):
        first = Candidate.from_element(
            _text_element(ordinal=1, content="证据A"), retrieval_path="dense"
        )
        second = Candidate.from_element(
            _text_element(ordinal=2, content="证据B", page=13),
            retrieval_path="bm25",
        )
        answer = GroundedAnswer(answer="答案只引用了第一条")
        answer.add_retrieved(first)
        answer.add_retrieved(second)
        answer.cite_candidate(first, "S1")

        assert len(answer.retrieved) == 2
        assert len(answer.citations) == 1
        assert answer.citations[0].element_id == first.element_id
        assert answer.text == "答案只引用了第一条"

    def test_raw_citation_without_element_id_is_invalid(self):
        with pytest.raises(ValueError, match="element_id"):
            Citation(marker="S1", element_id="")

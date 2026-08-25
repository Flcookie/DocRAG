"""Tests for DocRAG Step 3: ElementStore and graph/chunk lineage."""

from docrag import (
    Candidate,
    ContentType,
    DocumentElement,
    ElementStore,
    adapt_content_list,
    attach_chunk_lineage,
    attach_graph_lineage,
)
from docrag.ingestion.lineage import is_citation_ready_node, locate_candidate
from docrag.ingestion.schema import BoundingBox


def _element(**kwargs) -> DocumentElement:
    defaults = dict(
        document_id="doc-manual",
        source_path="technical_manual.pdf",
        parser="mineru",
        content_type=ContentType.TEXT,
        content="XXX 产品最大功率为 120kW。",
        ordinal=1,
        page=12,
        section="3.2 技术规格",
        bounding_box=BoundingBox(10, 20, 110, 40),
    )
    defaults.update(kwargs)
    return DocumentElement(**defaults)


class TestElementStore:
    def test_upsert_and_locate_roundtrip(self, tmp_path):
        store = ElementStore(tmp_path / "elements")
        element = _element()
        store.upsert([element])

        loaded = store.get(element.element_id)
        assert loaded is not None
        assert loaded.page == 12
        assert loaded.bounding_box.as_list() == [10.0, 20.0, 110.0, 40.0]

        location = store.locate(element.element_id)
        assert location is not None
        assert location.source_path == "technical_manual.pdf"
        assert location.page == 12
        assert location.bounding_box == [10.0, 20.0, 110.0, 40.0]

    def test_reload_from_disk(self, tmp_path):
        root = tmp_path / "elements"
        first = ElementStore(root)
        element = _element(content="持久化内容")
        first.upsert([element])

        second = ElementStore(root)
        restored = second.get(element.element_id)
        assert restored is not None
        assert restored.content == "持久化内容"
        assert restored.section == "3.2 技术规格"

    def test_reparse_replaces_same_document(self, tmp_path):
        store = ElementStore(tmp_path / "elements")
        old = _element(content="旧段落", ordinal=0)
        store.upsert([old])
        new = _element(content="新段落", ordinal=0)
        store.upsert([new])

        assert store.get(old.element_id) is None
        assert store.get(new.element_id) is not None
        assert len(store.list_for_document("doc-manual")) == 1

    def test_adapter_output_can_be_stored(self, tmp_path):
        elements = adapt_content_list(
            [
                {
                    "type": "table",
                    "table_caption": ["Table 3"],
                    "table_body": "| power | 120kW |",
                    "page_idx": 11,
                    "bbox": [1, 2, 3, 4],
                }
            ],
            document_id="doc-1",
            source_path="manual.pdf",
            parser="mineru",
        )
        store = ElementStore(tmp_path / "elements")
        store.upsert(elements)
        located = store.locate(elements[0].element_id)
        assert located is not None
        assert located.content_type == "table"
        assert located.page == 12


class TestLineage:
    def test_chunk_receives_element_locator(self):
        element = _element()
        chunk = attach_chunk_lineage({"content": element.content, "tokens": 8}, element)
        assert chunk["element_id"] == element.element_id
        assert chunk["page"] == 12
        assert chunk["bounding_box"] == [10.0, 20.0, 110.0, 40.0]
        assert chunk["full_doc_id"] == "doc-manual"

    def test_graph_node_can_cite_only_with_source_elements(self, tmp_path):
        element = _element()
        store = ElementStore(tmp_path / "elements")
        store.upsert([element])

        ungrounded = attach_graph_lineage(
            {
                "entity_name": "产品X",
                "description": "额定功率",
                "modality": "graph_entity",
            },
            [],
        )
        assert is_citation_ready_node(ungrounded) is False
        ungrounded_candidate = Candidate(
            candidate_id="g-ungrounded",
            content="产品X",
            rerank_text="产品X 额定功率",
            modality="graph_entity",
            retrieval_path="graph",
        )
        assert locate_candidate(store, ungrounded_candidate) is None

        grounded = attach_graph_lineage(
            {
                "entity_name": "产品X",
                "description": "额定功率",
                "modality": "graph_entity",
            },
            [element],
        )
        assert grounded["source_element_ids"] == [element.element_id]
        assert grounded["page"] == 12
        assert is_citation_ready_node(grounded) is True

        candidate = Candidate(
            candidate_id="g1",
            content="产品X",
            rerank_text="产品X 额定功率 120kW",
            modality="graph_entity",
            retrieval_path="graph",
            element_id=grounded["element_id"],
            source_element_ids=grounded["source_element_ids"],
        )
        location = locate_candidate(store, candidate)
        assert location is not None
        assert location.page == 12
        assert location.element_id == element.element_id

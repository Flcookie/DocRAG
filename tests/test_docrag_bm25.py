"""Tests for DocRAG BM25 text branch."""

from docrag import BM25Index, ContentType, DocumentElement, adapt_content_list
from docrag.retrieval.tokenize import tokenize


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


class TestTokenize:
    def test_keeps_standard_and_clause_numbers(self):
        tokens = tokenize("GB/T 18488.1 第 5.2 条")
        assert "gb/t" in tokens
        assert "18488.1" in tokens
        assert "5.2" in tokens
        assert "第" in tokens
        assert "条" in tokens

    def test_empty_text(self):
        assert tokenize("") == []
        assert tokenize("   ") == []


class TestBM25Index:
    def test_exact_id_beats_unrelated_prose(self):
        target = _element(
            "应符合 GB/T 18488.1 第 5.2 条的试验方法。",
            ordinal=0,
            page=8,
        )
        distractor = _element(
            "本章介绍公司发展历史与企业文化，不涉及试验条款。",
            ordinal=1,
            page=2,
            document_id="doc-other",
            source_path="culture.pdf",
        )
        index = BM25Index()
        index.upsert([distractor, target])

        hits = index.search("GB/T 18488.1 第 5.2 条", top_k=5)
        assert hits
        assert hits[0].element_id == target.element_id
        assert hits[0].retrieval_path == "bm25"
        assert hits[0].page == 8
        assert hits[0].ranks["bm25"] == 1

    def test_shares_element_id_with_adapter_output(self):
        elements = adapt_content_list(
            [
                {
                    "type": "text",
                    "text": "型号 XYZ-9000 额定功率 120kW",
                    "page_idx": 11,
                }
            ],
            document_id="doc-1",
            source_path="manual.pdf",
            parser="mineru",
        )
        index = BM25Index()
        indexed = index.upsert(elements)
        assert indexed == [elements[0].element_id]
        hits = index.search("XYZ-9000")
        assert hits[0].element_id == elements[0].element_id

    def test_table_and_image_use_text_view_not_pixels(self):
        table = DocumentElement(
            document_id="doc-1",
            source_path="manual.pdf",
            parser="mineru",
            content_type=ContentType.TABLE,
            content="| power | 120kW |",
            caption="Table 3 额定功率",
            ordinal=0,
            page=12,
        )
        image = DocumentElement(
            document_id="doc-1",
            source_path="manual.pdf",
            parser="mineru",
            content_type=ContentType.IMAGE,
            content="",
            caption="Figure 4 性能趋势",
            img_path="/abs/figure_4.png",
            ordinal=1,
            page=17,
        )
        index = BM25Index()
        index.upsert([table, image])
        table_hits = index.search("额定功率 Table 3")
        image_hits = index.search("性能趋势 Figure 4")
        assert table_hits[0].element_id == table.element_id
        assert image_hits[0].element_id == image.element_id
        assert image_hits[0].img_path.endswith("figure_4.png")
        assert image_hits[0].rerank_text != image.img_path

    def test_persist_and_reload(self, tmp_path):
        element = _element("条款编号 ABC-100 适用于本手册。")
        original = BM25Index()
        original.upsert([element])
        path = tmp_path / "bm25.json"
        original.save(path)

        loaded = BM25Index.load(path)
        hits = loaded.search("ABC-100")
        assert hits[0].element_id == element.element_id
        assert hits[0].page == 12

    def test_reindex_replaces_same_document(self):
        old = _element("旧型号 OLD-1", ordinal=0)
        new = _element("新型号 NEW-9", ordinal=0)
        index = BM25Index()
        index.upsert([old])
        index.upsert([new])
        assert [hit.element_id for hit in index.search("OLD-1")] == []
        assert index.search("NEW-9")[0].element_id == new.element_id

    def test_empty_query_returns_nothing(self):
        index = BM25Index()
        index.upsert([_element("有内容")])
        assert index.search("") == []

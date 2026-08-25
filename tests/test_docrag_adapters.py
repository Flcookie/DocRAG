"""Tests for DocRAG Step 2: parser routing, Docling page provenance, adapters."""

from docrag import ContentType, adapt_content_list, recommend_parser
from docrag.ingestion.docling_location import (
    attach_docling_location,
    page_idx_and_bbox_from_docling_block,
)
from docrag.ingestion.fields import page_from_content_item


class TestRecommendParser:
    def test_office_prefers_docling(self):
        assert recommend_parser("report.docx") == "docling"
        assert recommend_parser("slides.pptx") == "docling"
        assert recommend_parser("sheet.xlsx") == "docling"
        assert recommend_parser("page.html") == "docling"

    def test_pdf_and_images_prefer_mineru(self):
        assert recommend_parser("scan.pdf") == "mineru"
        assert recommend_parser("figure.png") == "mineru"

    def test_explicit_parser_wins(self):
        assert recommend_parser("report.docx", explicit="mineru") == "mineru"
        assert recommend_parser("scan.pdf", explicit="docling") == "docling"


class TestDoclingPageProvenance:
    def test_page_no_is_one_based_and_not_forged_from_counter(self):
        page_idx, bbox = page_idx_and_bbox_from_docling_block(
            {
                "label": "paragraph",
                "orig": "hello",
                "prov": [
                    {
                        "page_no": 12,
                        "bbox": {"l": 10.0, "t": 20.0, "r": 110.0, "b": 40.0},
                    }
                ],
            }
        )
        assert page_idx == 11
        assert bbox == [10.0, 20.0, 110.0, 40.0]

    def test_missing_provenance_does_not_invent_a_page(self):
        page_idx, bbox = page_idx_and_bbox_from_docling_block(
            {"label": "paragraph", "orig": "no page"}
        )
        assert page_idx is None
        assert bbox is None

    def test_attach_location_ignores_block_counter(self):
        # cnt=50 would previously become page_idx=5 via cnt // 10
        item = attach_docling_location(
            {"type": "text", "text": "额定功率 120kW"},
            {
                "label": "paragraph",
                "orig": "额定功率 120kW",
                "prov": [{"page_no": 3, "bbox": {"l": 1, "t": 2, "r": 3, "b": 4}}],
            },
        )
        assert item["page_idx"] == 2
        assert item["bbox"] == [1.0, 2.0, 3.0, 4.0]
        assert item["page_idx"] != 50 // 10

    def test_table_block_keeps_real_page(self):
        item = attach_docling_location(
            {
                "type": "table",
                "table_caption": "Table 3",
                "table_body": [["power", "120kW"]],
            },
            {"caption": "Table 3", "prov": [{"page_no": 12}]},
        )
        assert item["page_idx"] == 11
        assert item["page_idx"] != 99 // 10


class TestAdaptContentList:
    def test_mineru_text_table_image_formula(self):
        content_list = [
            {"type": "text", "text": "3.2 技术规格", "text_level": 2, "page_idx": 11},
            {
                "type": "text",
                "text": "产品说明段落。",
                "page_idx": 11,
                "bbox": [10, 20, 200, 40],
            },
            {
                "type": "table",
                "table_caption": ["Table 3"],
                "table_body": "| power | 120kW |",
                "page_idx": 11,
            },
            {
                "type": "image",
                "img_path": "/abs/figure_4.png",
                "image_caption": ["Figure 4: trend"],
                "page_idx": 16,
                "bbox": {"x0": 120, "y0": 340, "x1": 890, "y1": 720},
            },
            {
                "type": "equation",
                "latex": r"P = UI",
                "text": "power identity",
                "page_idx": 11,
            },
        ]
        elements = adapt_content_list(
            content_list,
            document_id="doc-1",
            source_path="technical_manual.pdf",
            parser="mineru",
        )
        by_type = {element.content_type: element for element in elements}
        # heading + paragraph + table + image + formula
        assert len(elements) == 5

        paragraph = [
            element
            for element in elements
            if element.content_type is ContentType.TEXT
            and "产品说明" in element.content
        ][0]
        assert paragraph.page == 12
        assert paragraph.section == "3.2 技术规格"
        assert paragraph.bounding_box.as_list() == [10.0, 20.0, 200.0, 40.0]
        assert paragraph.parser == "mineru"

        table = by_type[ContentType.TABLE]
        assert table.caption == "Table 3"
        assert "120kW" in table.content
        assert table.page == 12

        image = by_type[ContentType.IMAGE]
        assert image.page == 17
        assert image.caption == "Figure 4: trend"
        assert image.img_path.endswith("figure_4.png")
        assert image.bounding_box.as_list() == [120.0, 340.0, 890.0, 720.0]
        assert image.neighbors  # surrounding text is attached

        formula = by_type[ContentType.FORMULA]
        assert formula.content == r"P = UI"
        assert formula.caption == "power identity"

    def test_missing_page_stays_none(self):
        elements = adapt_content_list(
            [{"type": "text", "text": "no page here"}],
            document_id="doc-1",
            source_path="unknown.docx",
            parser="docling",
        )
        assert elements[0].page is None
        assert page_from_content_item({"type": "text"}) is None

    def test_adapter_does_not_care_which_parser_produced_the_list(self):
        mineru_like = adapt_content_list(
            [{"type": "text", "text": "same", "page_idx": 0}],
            document_id="doc-a",
            source_path="a.pdf",
            parser="mineru",
        )
        docling_like = adapt_content_list(
            [{"type": "text", "text": "same", "page_idx": 0, "bbox": [1, 2, 3, 4]}],
            document_id="doc-a",
            source_path="a.docx",
            parser="docling",
        )
        assert mineru_like[0].content_type is docling_like[0].content_type
        assert mineru_like[0].page == docling_like[0].page == 1
        assert docling_like[0].bounding_box is not None

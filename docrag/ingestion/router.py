"""Choose a parser by document type without binding it to the RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Union

OFFICE_HTML_EXTENSIONS = {
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
    ".html",
    ".htm",
    ".xhtml",
}
PDF_IMAGE_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpeg",
    ".jpg",
    ".bmp",
    ".tiff",
    ".tif",
    ".gif",
    ".webp",
}


def recommend_parser(
    file_path: Union[str, Path],
    *,
    explicit: str | None = None,
) -> str:
    """Return mineru | docling | paddleocr.

    Explicit user choice always wins. Otherwise Office/HTML prefer Docling,
    PDF/images prefer MinerU. This is a recommendation, not an exclusive bind.
    """
    if explicit:
        name = explicit.strip().lower()
        if name not in {"mineru", "docling", "paddleocr"}:
            raise ValueError(f"Unknown parser {explicit!r}")
        return name

    ext = Path(file_path).suffix.lower()
    if ext in OFFICE_HTML_EXTENSIONS:
        return "docling"
    if ext in PDF_IMAGE_EXTENSIONS:
        return "mineru"
    return "mineru"

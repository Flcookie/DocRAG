"""DocRAG: enterprise multimodal GraphRAG layered on RAG-Anything."""

from docrag.grounding.schema import Citation, GroundedAnswer, RetrievedItem
from docrag.ingestion.adapters import adapt_content_list
from docrag.ingestion.router import recommend_parser
from docrag.ingestion.schema import BoundingBox, ContentType, DocumentElement
from docrag.retrieval.schema import Candidate, QueryIntent, build_rerank_text

__version__ = "0.1.0"

__all__ = [
    "BoundingBox",
    "Candidate",
    "Citation",
    "ContentType",
    "DocumentElement",
    "GroundedAnswer",
    "QueryIntent",
    "RetrievedItem",
    "adapt_content_list",
    "build_rerank_text",
    "recommend_parser",
    "__version__",
]

__version__ = "0.1.0"

__all__ = [
    "BoundingBox",
    "Candidate",
    "Citation",
    "ContentType",
    "DocumentElement",
    "GroundedAnswer",
    "QueryIntent",
    "RetrievedItem",
    "build_rerank_text",
    "__version__",
]

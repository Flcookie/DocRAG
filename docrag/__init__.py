"""DocRAG: enterprise multimodal GraphRAG layered on RAG-Anything."""

from docrag.grounding.schema import Citation, GroundedAnswer, RetrievedItem
from docrag.ingestion.adapters import adapt_content_list
from docrag.ingestion.element_store import ElementLocation, ElementStore
from docrag.ingestion.lineage import attach_chunk_lineage, attach_graph_lineage
from docrag.ingestion.router import recommend_parser
from docrag.ingestion.schema import BoundingBox, ContentType, DocumentElement
from docrag.retrieval.bm25_index import BM25Index
from docrag.retrieval.rrf import RRF_K, fuse_text_ranks
from docrag.retrieval.schema import Candidate, QueryIntent, build_rerank_text

__version__ = "0.1.0"

__all__ = [
    "BoundingBox",
    "Candidate",
    "Citation",
    "ContentType",
    "DocumentElement",
    "ElementLocation",
    "ElementStore",
    "GroundedAnswer",
    "QueryIntent",
    "RetrievedItem",
    "adapt_content_list",
    "attach_chunk_lineage",
    "attach_graph_lineage",
    "BM25Index",
    "RRF_K",
    "build_rerank_text",
    "fuse_text_ranks",
    "recommend_parser",
    "__version__",
]

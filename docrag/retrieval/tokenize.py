"""Tokenize mixed Chinese/English enterprise document text for BM25.

Keep identifiers, clause numbers, and model codes as whole tokens so exact
queries such as ``GB/T 18488.1`` or ``5.2`` are not split away.
"""

from __future__ import annotations

import re

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Return BM25 tokens. Empty input yields an empty list."""
    if not text or not str(text).strip():
        return []
    source = str(text).strip().lower()
    tokens: list[str] = []
    for match in re.finditer(r"[a-z0-9][a-z0-9._/\-]*|[\u4e00-\u9fff]+", source):
        piece = match.group(0)
        if _CJK_RUN.fullmatch(piece):
            tokens.extend(list(piece))
            if len(piece) >= 2:
                tokens.extend(piece[i : i + 2] for i in range(len(piece) - 1))
        else:
            tokens.append(piece)
    return tokens

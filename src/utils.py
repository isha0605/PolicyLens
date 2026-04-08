from __future__ import annotations

import re
from typing import Iterable, List


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def split_into_chunks(text: str, chunk_size: int = 700, overlap: int = 100) -> List[str]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            overlap_text = current[-overlap:] if overlap > 0 else ""
            current = f"{overlap_text} {sentence}".strip()
        else:
            chunks.append(sentence[:chunk_size])
            current = sentence[chunk_size - overlap :] if overlap < len(sentence) else sentence

    if current:
        chunks.append(current)

    return [chunk for chunk in chunks if chunk]


def extract_candidate_clauses(text: str) -> List[str]:
    chunks = split_into_chunks(text, chunk_size=420, overlap=60)
    return [chunk for chunk in chunks if len(chunk.split()) > 6]


def keyword_hits(text: str, keywords: Iterable[str]) -> List[str]:
    lowered = text.lower()
    return [keyword for keyword in keywords if keyword.lower() in lowered]

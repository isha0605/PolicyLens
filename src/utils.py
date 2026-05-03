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
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", cleaned) if sentence.strip()]
    clauses: List[str] = []
    current: List[str] = []

    for sentence in sentences:
        candidate = " ".join(current + [sentence]).strip()
        if len(candidate) <= 420:
            current.append(sentence)
            continue

        if current:
            clauses.append(" ".join(current).strip())
        current = [sentence]

    if current:
        clauses.append(" ".join(current).strip())

    return [clause for clause in clauses if len(clause.split()) > 6]


def keyword_hits(text: str, keywords: Iterable[str]) -> List[str]:
    lowered = text.lower()
    return [keyword for keyword in keywords if keyword.lower() in lowered]

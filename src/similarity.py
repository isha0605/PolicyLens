from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils import split_into_chunks


@dataclass
class SearchResult:
    document: str
    chunk: str
    score: float


class SimilarityEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.metadata: List[Dict[str, str]] = []

    def build_index(self, documents: Dict[str, str]) -> int:
        self.metadata = []
        chunks: List[str] = []

        for doc_name, text in documents.items():
            for chunk in split_into_chunks(text):
                chunks.append(chunk)
                self.metadata.append({"document": doc_name, "chunk": chunk})

        if not chunks:
            self.index = None
            return 0

        embeddings = self.model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)
        vector_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(vector_dim)
        self.index.add(np.asarray(embeddings, dtype=np.float32))
        return len(chunks)

    def search(self, query: str, k: int = 5) -> List[SearchResult]:
        if not self.index or not self.metadata:
            return []

        query_embedding = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(np.asarray(query_embedding, dtype=np.float32), k)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            match = self.metadata[idx]
            results.append(
                SearchResult(
                    document=match["document"],
                    chunk=match["chunk"],
                    score=float(score),
                )
            )
        return results

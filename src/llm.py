from __future__ import annotations

import os
from typing import List

from groq import Groq

from src.similarity import SearchResult


def ask_policy_question(question: str, search_results: List[SearchResult]) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY is missing. Add it to `.env` to enable LLM Q&A."

    if not search_results:
        return "No relevant document context was found for that question."

    context = "\n\n".join(
        f"Document: {result.document}\nScore: {result.score:.3f}\nExcerpt: {result.chunk}"
        for result in search_results
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model="llama3-70b-8192",
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an insurance policy analyst. Answer only from the provided context. "
                    "If the answer is uncertain or absent, say so clearly."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nPolicy context:\n{context}",
            },
        ],
    )
    return completion.choices[0].message.content or "No answer returned."

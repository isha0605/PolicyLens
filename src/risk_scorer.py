from __future__ import annotations

from typing import Dict, List

from src.utils import extract_candidate_clauses, keyword_hits


RISK_SIGNALS = {
    "high": [
        "sole discretion",
        "notwithstanding anything",
        "material change in risk",
        "without notice",
        "immediately terminate",
        "unlimited",
        "indemnify us",
    ],
    "medium": [
        "reasonable efforts",
        "as applicable",
        "from time to time",
        "may request",
        "subject to approval",
        "commercially reasonable",
        "best efforts",
    ],
}


def score_risk_clauses(text: str) -> List[Dict[str, object]]:
    clauses = extract_candidate_clauses(text)
    scored: List[Dict[str, object]] = []

    for clause in clauses:
        high_hits = keyword_hits(clause, RISK_SIGNALS["high"])
        medium_hits = keyword_hits(clause, RISK_SIGNALS["medium"])

        if not high_hits and not medium_hits:
            continue

        score = min(100, len(high_hits) * 35 + len(medium_hits) * 15 + 20)
        level = "High" if score >= 60 else "Medium"
        reasons = high_hits + medium_hits

        scored.append(
            {
                "clause": clause,
                "score": score,
                "level": level,
                "reasons": reasons,
            }
        )

    return sorted(scored, key=lambda item: item["score"], reverse=True)

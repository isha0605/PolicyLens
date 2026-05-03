from __future__ import annotations

import re
from typing import Dict, List

from src.utils import extract_candidate_clauses, keyword_hits


COVERAGE_TOPICS = {
    "Flood": {
        "covered": ["flood coverage", "flood is covered", "flood damage"],
        "excluded": ["flood losses unless", "does not cover flood", "excluding flood"],
    },
    "Fraud / Concealment": {
        "covered": [],
        "excluded": ["fraud", "concealment", "undisclosed material facts"],
    },
    "Wear and Tear": {
        "covered": [],
        "excluded": ["wear and tear", "gradual deterioration"],
    },
    "War / Sanctions": {
        "covered": [],
        "excluded": ["war", "sanction"],
    },
    "Experimental Treatment": {
        "covered": [],
        "excluded": ["experimental treatment", "non prescribed experimental"],
    },
    "Commercial Use": {
        "covered": [],
        "excluded": ["commercial delivery", "commercial use", "business use"],
    },
    "Waiting Period": {
        "covered": ["waiting period", "waiting periods"],
        "excluded": [],
    },
    "Termination Rights": {
        "covered": [],
        "excluded": ["terminate coverage", "immediately terminate"],
    },
    "Underwriting Approval": {
        "covered": [],
        "excluded": ["subject to underwriting approval", "underwriting approval"],
    },
}


OBLIGATION_PATTERNS = [
    r"[^.]*\b(?:must|shall|is required to|are required to|must be|shall be)\b[^.]{0,180}\.",
    r"[^.]*\bwithin\s+\d+\s+(?:day|days|month|months)\b[^.]{0,180}\.",
    r"[^.]*\bbefore\s+the\s+(?:start|end|first day)\b[^.]{0,180}\.",
]


def _guess_owner(clause: str) -> str:
    lowered = clause.lower()
    if any(term in lowered for term in ["insured", "policyholder", "you ", "claimant"]):
        return "Policyholder"
    if any(term in lowered for term in ["insurer", "company", "we ", "our "]):
        return "Insurer"
    return "Reviewer"


def _guess_due_window(clause: str) -> str:
    match = re.search(r"\bwithin\s+\d+\s+(?:day|days|month|months)\b", clause, flags=re.IGNORECASE)
    if match:
        return match.group(0).title()
    if "before the start" in clause.lower():
        return "Before policy start"
    if "first day" in clause.lower():
        return "First day of cycle"
    if "15 days" in clause.lower():
        return "Within 15 days"
    return "Not specified"


def extract_obligations(text: str) -> List[Dict[str, str]]:
    matches: List[str] = []
    for pattern in OBLIGATION_PATTERNS:
        matches.extend(re.findall(pattern, text, flags=re.IGNORECASE))

    obligations: List[Dict[str, str]] = []
    seen = set()
    for match in matches:
        clause = " ".join(match.split())
        if clause.lower() in seen or len(clause.split()) < 5:
            continue
        seen.add(clause.lower())
        obligations.append(
            {
                "Owner": _guess_owner(clause),
                "Due window": _guess_due_window(clause),
                "Obligation": clause,
            }
        )
    return obligations


def coverage_gap_matrix(documents: Dict[str, str]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for doc_name, text in documents.items():
        lowered = text.lower()
        for topic, signals in COVERAGE_TOPICS.items():
            covered_hits = keyword_hits(lowered, signals["covered"])
            excluded_hits = keyword_hits(lowered, signals["excluded"])

            if excluded_hits and covered_hits:
                status = "Conditional / Needs review"
                evidence = ", ".join(sorted(set(excluded_hits + covered_hits)))
            elif excluded_hits:
                status = "Excluded or restricted"
                evidence = ", ".join(sorted(set(excluded_hits)))
            elif covered_hits:
                status = "Mentioned"
                evidence = ", ".join(sorted(set(covered_hits)))
            else:
                status = "Not found"
                evidence = "No explicit signal"

            rows.append(
                {
                    "Document": doc_name,
                    "Coverage area": topic,
                    "Status": status,
                    "Evidence": evidence,
                }
            )
    return rows


def document_comparison(
    documents: Dict[str, str],
    entities_by_doc: Dict[str, Dict[str, List[str]]],
    risk_by_doc: Dict[str, List[Dict[str, object]]],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    gap_rows = coverage_gap_matrix(documents)
    for doc_name, text in documents.items():
        exclusions = [
            row["Coverage area"]
            for row in gap_rows
            if row["Document"] == doc_name and row["Status"] in {"Excluded or restricted", "Conditional / Needs review"}
        ]
        rows.append(
            {
                "Document": doc_name,
                "Pages / density": f"{max(1, len(text) // 2500)} est. sections",
                "Entities": sum(len(values) for values in entities_by_doc.get(doc_name, {}).values()),
                "High risks": sum(1 for risk in risk_by_doc.get(doc_name, []) if risk.get("level") == "High"),
                "Restricted areas": ", ".join(exclusions[:5]) if exclusions else "None detected",
            }
        )
    return rows


def action_items(
    documents: Dict[str, str],
    risk_by_doc: Dict[str, List[Dict[str, object]]],
    obligations_by_doc: Dict[str, List[Dict[str, str]]],
) -> List[Dict[str, str]]:
    actions: List[Dict[str, str]] = []

    for doc_name, risks in risk_by_doc.items():
        for risk in risks[:3]:
            level = str(risk.get("level", "Medium"))
            priority = "Critical" if level == "High" and int(risk.get("score", 0)) >= 85 else level
            actions.append(
                {
                    "Priority": priority,
                    "Action": "Review or negotiate high-exposure clause",
                    "Document": doc_name,
                    "Why it matters": ", ".join(str(reason) for reason in risk.get("reasons", [])),
                    "Evidence": str(risk.get("clause", "")),
                }
            )

    for doc_name, obligations in obligations_by_doc.items():
        for obligation in obligations[:3]:
            actions.append(
                {
                    "Priority": "Operational",
                    "Action": f"Track obligation for {obligation['Owner']}",
                    "Document": doc_name,
                    "Why it matters": obligation["Due window"],
                    "Evidence": obligation["Obligation"],
                }
            )

    for gap in coverage_gap_matrix(documents):
        if gap["Status"] in {"Excluded or restricted", "Conditional / Needs review"}:
            actions.append(
                {
                    "Priority": "Coverage gap",
                    "Action": f"Confirm {gap['Coverage area']} exposure",
                    "Document": gap["Document"],
                    "Why it matters": gap["Status"],
                    "Evidence": gap["Evidence"],
                }
            )

    priority_order = {"Critical": 0, "High": 1, "Coverage gap": 2, "Operational": 3, "Medium": 4}
    return sorted(actions, key=lambda item: priority_order.get(item["Priority"], 9))

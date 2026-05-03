from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


RISK_PLAYBOOK = [
    {
        "Scenario": "Insurer discretion to deny claims",
        "Reference": "claim denial at sole discretion incomplete documents discretionary settlement",
        "Impact": "Claims can be denied or delayed even when the loss appears covered.",
        "Owner": "Legal",
        "Recommended next step": "Narrow discretion language and require objective denial criteria.",
        "Negotiation ask": "Replace broad discretion with a documented review standard and cure period.",
    },
    {
        "Scenario": "Coverage changes without notice",
        "Reference": "terms revised without notice regulation unilateral change",
        "Impact": "Coverage or claim requirements may change before the policyholder can react.",
        "Owner": "Compliance",
        "Recommended next step": "Require notice, effective-date language, and regulatory-change documentation.",
        "Negotiation ask": "Add written notice and a minimum response window before changes apply.",
    },
    {
        "Scenario": "Immediate termination after fraud or concealment",
        "Reference": "immediately terminate coverage fraud deliberate concealment",
        "Impact": "A disputed fact issue may end coverage abruptly and affect open claims.",
        "Owner": "Legal",
        "Recommended next step": "Confirm termination trigger, cure rights, and impact on pending claims.",
        "Negotiation ask": "Limit termination to proven material fraud after written notice.",
    },
    {
        "Scenario": "Underwriting approval dependency",
        "Reference": "subject to underwriting approval material change in risk waiting periods",
        "Impact": "Coverage may not attach, renew, or expand until approval conditions are satisfied.",
        "Owner": "Risk Operations",
        "Recommended next step": "Track approval dependencies and list documents required for approval.",
        "Negotiation ask": "Define approval SLA and default outcome if the insurer does not respond.",
    },
    {
        "Scenario": "Excluded flood or catastrophe exposure",
        "Reference": "flood losses unless flood coverage endorsed catastrophe excluded",
        "Impact": "A major loss category may be uninsured unless a specific endorsement exists.",
        "Owner": "Broker / Risk Manager",
        "Recommended next step": "Confirm endorsement availability, sublimits, and deductible exposure.",
        "Negotiation ask": "Add endorsement terms or document alternative coverage before binding.",
    },
    {
        "Scenario": "Commercial or business-use exclusion",
        "Reference": "commercial delivery commercial use business use exclusion",
        "Impact": "Ordinary business activity may invalidate claims if usage is misclassified.",
        "Owner": "Operations",
        "Recommended next step": "Map real-world use cases against policy restrictions.",
        "Negotiation ask": "Add permitted-use carveouts or a business-use endorsement.",
    },
    {
        "Scenario": "War sanctions or experimental treatment exclusion",
        "Reference": "war sanctions experimental treatment non prescribed treatment exclusion",
        "Impact": "High-cost or regulated scenarios may be excluded from reimbursement.",
        "Owner": "Claims / Compliance",
        "Recommended next step": "Confirm whether exclusions conflict with business or employee risk profile.",
        "Negotiation ask": "Clarify definitions and exceptions for medically necessary or compliant scenarios.",
    },
    {
        "Scenario": "Operational payment or notice deadline",
        "Reference": "premium payable within days first day invoice before start policy period",
        "Impact": "Missed deadlines can create lapse, denial, or late-payment disputes.",
        "Owner": "Finance / Operations",
        "Recommended next step": "Add the obligation to a compliance calendar with owner and reminder.",
        "Negotiation ask": "Request grace period language and written notice before lapse.",
    },
]


RULES: List[Tuple[int, List[str]]] = [
    (1, ["without notice", "unilateral change", "required by regulation"]),
    (2, ["immediately terminate", "terminate coverage", "deliberate concealment"]),
    (0, ["sole discretion", "claim may be denied", "documents are materially incomplete"]),
    (3, ["underwriting approval", "material change in risk", "waiting periods"]),
    (4, ["flood losses unless", "flood coverage", "flood"]),
    (5, ["commercial delivery", "commercial use", "business use"]),
    (6, ["experimental treatment", "non prescribed experimental", "war", "sanction"]),
    (7, ["premium", "within 15 days", "payable", "first day of each month"]),
    (2, ["fraud", "concealment", "undisclosed material facts"]),
]


def _rule_match(text: str) -> tuple[int, List[str]] | None:
    lowered = text.lower()
    for playbook_idx, phrases in RULES:
        signals = [phrase for phrase in phrases if phrase in lowered]
        if signals:
            return playbook_idx, signals
    return None


def _encode(model, values: List[str]) -> np.ndarray:
    return np.asarray(model.encode(values, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)


def _rule_confidence(signals: List[str], semantic_score: float) -> float:
    phrase_strength = min(0.24, 0.06 * len(signals))
    specificity = min(0.08, sum(len(signal.split()) for signal in signals) * 0.008)
    semantic_component = min(0.18, max(semantic_score, 0.0) * 0.24)
    return min(0.98, 0.58 + phrase_strength + specificity + semantic_component)


def enrich_actions_with_playbook(actions: List[Dict[str, str]], model) -> List[Dict[str, str]]:
    if not actions:
        return []

    playbook_text = [entry["Reference"] for entry in RISK_PLAYBOOK]
    action_text = [
        " ".join(
            [
                action.get("Priority", ""),
                action.get("Action", ""),
                action.get("Why it matters", ""),
                action.get("Evidence", ""),
            ]
        )
        for action in actions
    ]

    playbook_vectors = _encode(model, playbook_text)
    action_vectors = _encode(model, action_text)
    similarity = action_vectors @ playbook_vectors.T

    enriched: List[Dict[str, str]] = []
    for idx, action in enumerate(actions):
        rule_match = _rule_match(action_text[idx])
        match_idx = rule_match[0] if rule_match is not None else int(np.argmax(similarity[idx]))
        confidence = float(similarity[idx][match_idx])
        routing_signals = "semantic nearest-neighbor"
        if rule_match is not None:
            confidence = max(confidence, _rule_confidence(rule_match[1], confidence))
            routing_signals = ", ".join(rule_match[1])
        playbook = RISK_PLAYBOOK[match_idx]
        enriched.append(
            {
                **action,
                "ML match": playbook["Scenario"],
                "Match confidence": f"{confidence:.2f}",
                "Routing signals": routing_signals,
                "Business impact": playbook["Impact"],
                "Owner": playbook["Owner"],
                "Recommended next step": playbook["Recommended next step"],
                "Negotiation ask": playbook["Negotiation ask"],
            }
        )

    return enriched


def semantic_action_clusters(actions: List[Dict[str, str]], model, threshold: float = 0.72) -> List[Dict[str, object]]:
    if not actions:
        return []

    texts = [
        " ".join([action.get("ML match", ""), action.get("Action", ""), action.get("Evidence", "")])
        for action in actions
    ]
    vectors = _encode(model, texts)
    assigned = set()
    clusters: List[Dict[str, object]] = []

    for idx, action in enumerate(actions):
        if idx in assigned:
            continue
        sims = vectors @ vectors[idx]
        member_indices = [member_idx for member_idx, score in enumerate(sims) if score >= threshold]
        assigned.update(member_indices)
        members = [actions[member_idx] for member_idx in member_indices]
        clusters.append(
            {
                "Theme": action.get("ML match", action.get("Action", "Review theme")),
                "Items": len(members),
                "Documents": ", ".join(sorted({member["Document"] for member in members})),
                "Highest priority": members[0]["Priority"],
                "Recommended next step": action.get("Recommended next step", ""),
                "Representative evidence": members[0]["Evidence"],
            }
        )

    priority_order = {"Critical": 0, "High": 1, "Coverage gap": 2, "Operational": 3, "Medium": 4}
    merged: Dict[str, Dict[str, object]] = {}
    for cluster in clusters:
        theme = str(cluster["Theme"])
        if theme not in merged:
            merged[theme] = cluster
            continue

        existing = merged[theme]
        existing["Items"] = int(existing["Items"]) + int(cluster["Items"])
        existing_documents = set(str(existing["Documents"]).split(", "))
        new_documents = set(str(cluster["Documents"]).split(", "))
        existing["Documents"] = ", ".join(sorted(existing_documents | new_documents))
        if priority_order.get(str(cluster["Highest priority"]), 9) < priority_order.get(
            str(existing["Highest priority"]), 9
        ):
            existing["Highest priority"] = cluster["Highest priority"]
            existing["Recommended next step"] = cluster["Recommended next step"]
            existing["Representative evidence"] = cluster["Representative evidence"]

    return sorted(merged.values(), key=lambda item: priority_order.get(str(item["Highest priority"]), 9))

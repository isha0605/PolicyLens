from __future__ import annotations

import re
from typing import Dict, List

import spacy
from spacy.language import Language
from spacy.pipeline import EntityRuler


POLICY_LABELS = {
    "COVERAGE_LIMIT": [
        {"label": "COVERAGE_LIMIT", "pattern": [{"LOWER": {"IN": ["limit", "limits", "coverage"]}}, {"LOWER": {"IN": ["of", "up", "upto", "up"]}, "OP": "?"}, {"TEXT": {"REGEX": r"[$₹€£]?\d[\d,]*(?:\.\d+)?"}}]},
    ],
    "EXCLUSION": [
        {"label": "EXCLUSION", "pattern": "This policy does not cover"},
        {"label": "EXCLUSION", "pattern": "We shall not be liable"},
        {"label": "EXCLUSION", "pattern": "Exclusions"},
    ],
    "RISK_CLAUSE": [
        {"label": "RISK_CLAUSE", "pattern": "subject to underwriting approval"},
        {"label": "RISK_CLAUSE", "pattern": "at our sole discretion"},
        {"label": "RISK_CLAUSE", "pattern": "material change in risk"},
    ],
    "PREMIUM_TERM": [
        {"label": "PREMIUM_TERM", "pattern": "premium shall be payable"},
        {"label": "PREMIUM_TERM", "pattern": "annual premium"},
        {"label": "PREMIUM_TERM", "pattern": "monthly premium"},
    ],
}


def load_policy_nlp() -> Language:
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        nlp = spacy.blank("en")

    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")

    if "entity_ruler" in nlp.pipe_names:
        nlp.remove_pipe("entity_ruler")

    ruler = nlp.add_pipe("entity_ruler", before="ner" if "ner" in nlp.pipe_names else None)
    assert isinstance(ruler, EntityRuler)
    patterns = [pattern for pattern_group in POLICY_LABELS.values() for pattern in pattern_group]
    ruler.add_patterns(patterns)
    return nlp


def extract_entities(text: str) -> Dict[str, List[str]]:
    nlp = load_policy_nlp()
    doc = nlp(text or "")

    entities: Dict[str, List[str]] = {
        "COVERAGE_LIMIT": [],
        "EXCLUSION": [],
        "RISK_CLAUSE": [],
        "PREMIUM_TERM": [],
    }

    for ent in doc.ents:
        if ent.label_ in entities and ent.text not in entities[ent.label_]:
            entities[ent.label_].append(ent.text.strip())

    regex_matches = {
        "COVERAGE_LIMIT": re.findall(
            r"(?:sum insured|coverage limit|limit of liability|up to)\s*[:\-]?\s*([$₹€£]?\s?\d[\d,]*(?:\.\d+)?)",
            text,
            flags=re.IGNORECASE,
        ),
        "PREMIUM_TERM": re.findall(
            r"((?:annual|monthly|quarterly)\s+premium[^.]{0,80})",
            text,
            flags=re.IGNORECASE,
        ),
        "EXCLUSION": re.findall(
            r"((?:shall not cover|does not cover|excluding)[^.]{0,120})",
            text,
            flags=re.IGNORECASE,
        ),
        "RISK_CLAUSE": re.findall(
            r"((?:sole discretion|material change in risk|subject to underwriting approval)[^.]{0,120})",
            text,
            flags=re.IGNORECASE,
        ),
    }

    for label, matches in regex_matches.items():
        for match in matches:
            cleaned = match.strip()
            if cleaned and cleaned not in entities[label]:
                entities[label].append(cleaned)

    return entities

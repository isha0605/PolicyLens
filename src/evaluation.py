from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from src.extractor import ExtractedDocument, extract_text_from_pdf
from src.llm import ask_policy_question
from src.ner import extract_entities
from src.risk_scorer import score_risk_clauses
from src.similarity import SimilarityEngine


ENTITY_LABELS = ["COVERAGE_LIMIT", "EXCLUSION", "RISK_CLAUSE", "PREMIUM_TERM"]
REGULATORY_TERMS = [
    "regulation",
    "regulatory",
    "law",
    "statute",
    "compliance",
    "notice",
    "sanction",
    "required by regulation",
]


@dataclass
class CorpusMetrics:
    documents: int
    pages: int
    avg_pages: float
    searchable_chunks: int
    entity_mentions: int
    entity_mentions_by_label: Dict[str, int]
    entity_precision: Optional[float]
    entity_true_positives: Optional[int]
    entity_false_positives: Optional[int]


@dataclass
class SearchMetrics:
    queries: int
    top_k: int
    retrieval_accuracy: Optional[float]
    avg_search_seconds: Optional[float]
    manual_baseline_seconds: int
    speedup: Optional[float]


@dataclass
class RiskMetrics:
    flagged_clauses: int
    high_exposure_clauses: int
    regulatory_risk_flags: int
    previously_missed_regulatory_risks: Optional[int]


@dataclass
class QAMetrics:
    questions: int
    answer_correctness: Optional[float]
    retrieval_context_accuracy: Optional[float]
    used_llm: bool


@dataclass
class ResumeMetricReport:
    corpus: CorpusMetrics
    search: SearchMetrics
    risk: RiskMetrics
    qa: QAMetrics
    resume_bullets: List[str]


def load_json(path: str | Path | None) -> object | None:
    if not path:
        return None
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_pdf_documents(pdf_dir: str | Path) -> List[ExtractedDocument]:
    pdf_paths = sorted(Path(pdf_dir).glob("*.pdf"))
    return [extract_text_from_pdf(path) for path in pdf_paths]


def _norm(value: str) -> str:
    return " ".join(value.lower().split())


def _matches_expected(prediction: str, expected_values: Iterable[str]) -> bool:
    normalized_prediction = _norm(prediction)
    for expected in expected_values:
        normalized_expected = _norm(expected)
        if normalized_expected in normalized_prediction or normalized_prediction in normalized_expected:
            return True
    return False


def compute_entity_precision(
    entities_by_doc: Dict[str, Dict[str, List[str]]],
    gold_entities: Optional[Dict[str, Dict[str, List[str]]]],
) -> tuple[Optional[float], Optional[int], Optional[int]]:
    if not gold_entities:
        return None, None, None
    if not any(doc_name in gold_entities for doc_name in entities_by_doc):
        return None, None, None

    true_positives = 0
    false_positives = 0

    for doc_name, labels in entities_by_doc.items():
        doc_gold = gold_entities.get(doc_name, {})
        for label, predictions in labels.items():
            expected = doc_gold.get(label, [])
            for prediction in predictions:
                if _matches_expected(prediction, expected):
                    true_positives += 1
                else:
                    false_positives += 1

    total_predictions = true_positives + false_positives
    if total_predictions == 0:
        return None, true_positives, false_positives
    return true_positives / total_predictions, true_positives, false_positives


def _query_hit(results, query_case: Dict[str, object]) -> bool:
    expected_document = query_case.get("expected_document")
    expected_terms = [str(term).lower() for term in query_case.get("expected_terms", [])]
    combined_context = " ".join(result.chunk.lower() for result in results)

    document_hit = not expected_document or any(result.document == expected_document for result in results)
    terms_hit = not expected_terms or all(term in combined_context for term in expected_terms)
    return document_hit and terms_hit


def evaluate_search(
    engine: SimilarityEngine,
    query_cases: Optional[List[Dict[str, object]]],
    top_k: int,
    manual_baseline_seconds: int,
) -> SearchMetrics:
    if not query_cases:
        return SearchMetrics(
            queries=0,
            top_k=top_k,
            retrieval_accuracy=None,
            avg_search_seconds=None,
            manual_baseline_seconds=manual_baseline_seconds,
            speedup=None,
        )

    hits = 0
    timings: List[float] = []
    for query_case in query_cases:
        started = time.perf_counter()
        results = engine.search(str(query_case["query"]), k=top_k)
        timings.append(time.perf_counter() - started)
        if _query_hit(results, query_case):
            hits += 1

    avg_search_seconds = statistics.mean(timings)
    return SearchMetrics(
        queries=len(query_cases),
        top_k=top_k,
        retrieval_accuracy=hits / len(query_cases),
        avg_search_seconds=avg_search_seconds,
        manual_baseline_seconds=manual_baseline_seconds,
        speedup=manual_baseline_seconds / avg_search_seconds if avg_search_seconds else None,
    )


def evaluate_qa(
    engine: SimilarityEngine,
    qa_cases: Optional[List[Dict[str, object]]],
    top_k: int,
    use_llm: bool,
) -> QAMetrics:
    if not qa_cases:
        return QAMetrics(questions=0, answer_correctness=None, retrieval_context_accuracy=None, used_llm=use_llm)

    retrieval_hits = 0
    answer_hits = 0
    llm_failures = 0

    for qa_case in qa_cases:
        results = engine.search(str(qa_case["question"]), k=top_k)
        expected_terms = [str(term).lower() for term in qa_case.get("expected_terms", [])]
        context = " ".join(result.chunk.lower() for result in results)
        retrieval_ok = all(term in context for term in expected_terms)
        retrieval_hits += int(retrieval_ok)

        if use_llm:
            answer = ask_policy_question(str(qa_case["question"]), results).lower()
            if answer.startswith("groq connection failed") or answer.startswith("groq api error"):
                llm_failures += 1
                continue
            answer_hits += int(all(term in answer for term in expected_terms))

    return QAMetrics(
        questions=len(qa_cases),
        answer_correctness=(answer_hits / len(qa_cases)) if use_llm and llm_failures == 0 else None,
        retrieval_context_accuracy=retrieval_hits / len(qa_cases),
        used_llm=use_llm and llm_failures == 0,
    )


def evaluate_risks(
    risk_by_doc: Dict[str, List[Dict[str, object]]],
    missed_risk_cases: Optional[List[Dict[str, object]]],
) -> RiskMetrics:
    all_risks = [risk for risks in risk_by_doc.values() for risk in risks]
    high_exposure = [risk for risk in all_risks if risk.get("level") == "High"]
    regulatory_flags = [
        risk
        for risk in high_exposure
        if any(term in str(risk.get("clause", "")).lower() for term in REGULATORY_TERMS)
    ]

    missed_hits: Optional[int] = None
    if missed_risk_cases is not None:
        missed_hits = 0
        for case in missed_risk_cases:
            doc_name = str(case["document"])
            expected_terms = [str(term).lower() for term in case.get("expected_terms", [])]
            flagged_text = " ".join(str(risk.get("clause", "")).lower() for risk in risk_by_doc.get(doc_name, []))
            missed_hits += int(all(term in flagged_text for term in expected_terms))

    return RiskMetrics(
        flagged_clauses=len(all_risks),
        high_exposure_clauses=len(high_exposure),
        regulatory_risk_flags=len(regulatory_flags),
        previously_missed_regulatory_risks=missed_hits,
    )


def build_resume_bullets(report: ResumeMetricReport) -> List[str]:
    corpus = report.corpus
    search = report.search
    risk = report.risk
    qa = report.qa

    precision_text = ""
    if corpus.entity_precision is not None:
        precision_text = f" with {corpus.entity_precision:.0%} precision on a gold-labeled validation set"

    bullets = [
        (
            f"Processed {corpus.documents}+ insurance policy PDFs ({corpus.avg_pages:.0f} avg pages), "
            f"extracting {corpus.entity_mentions:,}+ entity mentions across coverage, exclusion, risk, "
            f"and premium labels{precision_text}."
        )
    ]

    if search.avg_search_seconds is not None and search.speedup is not None:
        bullets.append(
            f"Benchmarked FAISS semantic search across {corpus.documents}+ documents, reducing risk clause "
            f"lookup from {search.manual_baseline_seconds // 60} minutes manually to "
            f"{search.avg_search_seconds:.2f} seconds on average ({search.speedup:.0f}x faster)."
        )

    risk_tail = ""
    if risk.previously_missed_regulatory_risks is not None:
        noun = "risk" if risk.previously_missed_regulatory_risks == 1 else "risks"
        risk_tail = (
            f", including {risk.previously_missed_regulatory_risks} {noun} "
            "marked as missed in manual review"
        )
    bullets.append(
        f"Automated risk scoring flagged {risk.high_exposure_clauses} high-exposure clauses"
        f"{risk_tail}."
    )

    if qa.answer_correctness is not None:
        bullets.append(
            f"Evaluated LLM policy Q&A on {qa.questions} curated questions, achieving "
            f"{qa.answer_correctness:.0%} answer correctness with retrieved policy context."
        )
    elif qa.retrieval_context_accuracy is not None:
        bullets.append(
            f"Evaluated retrieval-grounded policy Q&A on {qa.questions} curated questions, placing expected "
            f"answer evidence in context {qa.retrieval_context_accuracy:.0%} of the time."
        )

    return bullets


def generate_report(
    documents: List[ExtractedDocument],
    gold_entities: Optional[Dict[str, Dict[str, List[str]]]] = None,
    search_cases: Optional[List[Dict[str, object]]] = None,
    qa_cases: Optional[List[Dict[str, object]]] = None,
    missed_risk_cases: Optional[List[Dict[str, object]]] = None,
    top_k: int = 5,
    manual_baseline_seconds: int = 900,
    use_llm: bool = False,
) -> ResumeMetricReport:
    doc_text_map = {document.name: document.text for document in documents if document.text}
    entities_by_doc = {document.name: extract_entities(document.text) for document in documents}
    risk_by_doc = {document.name: score_risk_clauses(document.text) for document in documents}

    engine = SimilarityEngine()
    searchable_chunks = engine.build_index(doc_text_map)

    entity_mentions_by_label = {
        label: sum(len(entities.get(label, [])) for entities in entities_by_doc.values()) for label in ENTITY_LABELS
    }
    entity_mentions = sum(entity_mentions_by_label.values())
    precision, true_positives, false_positives = compute_entity_precision(entities_by_doc, gold_entities)
    page_count = sum(len(document.pages) for document in documents)

    corpus = CorpusMetrics(
        documents=len(documents),
        pages=page_count,
        avg_pages=(page_count / len(documents)) if documents else 0,
        searchable_chunks=searchable_chunks,
        entity_mentions=entity_mentions,
        entity_mentions_by_label=entity_mentions_by_label,
        entity_precision=precision,
        entity_true_positives=true_positives,
        entity_false_positives=false_positives,
    )
    search = evaluate_search(engine, search_cases, top_k, manual_baseline_seconds)
    risk = evaluate_risks(risk_by_doc, missed_risk_cases)
    qa = evaluate_qa(engine, qa_cases, top_k, use_llm)

    report = ResumeMetricReport(corpus=corpus, search=search, risk=risk, qa=qa, resume_bullets=[])
    report.resume_bullets = build_resume_bullets(report)
    return report


def report_to_dict(report: ResumeMetricReport) -> Dict[str, object]:
    return asdict(report)


def report_to_markdown(report: ResumeMetricReport) -> str:
    data = report_to_dict(report)
    lines = ["# PolicyLens Resume Metrics", "", "## Resume Bullets", ""]
    lines.extend(f"- {bullet}" for bullet in report.resume_bullets)
    lines.extend(["", "## Metric Details", "", "```json", json.dumps(data, indent=2), "```", ""])
    return "\n".join(lines)

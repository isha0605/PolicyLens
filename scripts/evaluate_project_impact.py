from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.decision_intelligence import enrich_actions_with_playbook, semantic_action_clusters
from src.evaluation import generate_report, load_json, load_pdf_documents
from src.insights import action_items, coverage_gap_matrix, extract_obligations
from src.ner import extract_entities
from src.risk_scorer import score_risk_clauses
from src.similarity import SimilarityEngine


def pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.0%}"


def main() -> None:
    documents = load_pdf_documents("sample_policies")
    doc_text_map = {document.name: document.text for document in documents if document.text}
    entities_by_doc = {document.name: extract_entities(document.text) for document in documents}
    risk_by_doc = {document.name: score_risk_clauses(document.text) for document in documents}
    obligations_by_doc = {document.name: extract_obligations(document.text) for document in documents}

    engine = SimilarityEngine()
    chunks = engine.build_index(doc_text_map)
    actions = enrich_actions_with_playbook(action_items(doc_text_map, risk_by_doc, obligations_by_doc), engine.model)
    clusters = semantic_action_clusters(actions, engine.model)
    coverage_rows = coverage_gap_matrix(doc_text_map)

    eval_report = generate_report(
        documents=documents,
        gold_entities=load_json("evaluation/entity_gold_sample.json"),
        search_cases=load_json("evaluation/search_queries_sample.json"),
        qa_cases=load_json("evaluation/qa_eval_sample.json"),
        missed_risk_cases=load_json("evaluation/missed_risks_sample.json"),
    )

    high_risks = sum(1 for risks in risk_by_doc.values() for risk in risks if risk.get("level") == "High")
    obligations = sum(len(items) for items in obligations_by_doc.values())
    restricted = [
        row
        for row in coverage_rows
        if row["Status"] in {"Excluded or restricted", "Conditional / Needs review"}
    ]
    avg_confidence = sum(float(action["Match confidence"]) for action in actions) / len(actions) if actions else 0
    owners = sorted({action["Owner"] for action in actions})

    lines = [
        "# PolicyLens Project Impact Evaluation",
        "",
        "## Executive Assessment",
        "",
        "PolicyLens has moved beyond PDF parsing into a decision-support workflow: it identifies high-risk clauses, maps coverage gaps, extracts obligations, assigns owners, and recommends negotiation asks. The strongest portfolio story is now risk triage and operational follow-through, not generic document Q&A.",
        "",
        "## Measured Impact On Sample Corpus",
        "",
        f"- Documents analyzed: {len(documents)}",
        f"- Pages parsed: {eval_report.corpus.pages}",
        f"- Searchable evidence chunks: {chunks}",
        f"- Entity mentions extracted: {eval_report.corpus.entity_mentions}",
        f"- Entity precision on sample gold labels: {pct(eval_report.corpus.entity_precision)}",
        f"- High-exposure clauses flagged: {high_risks}",
        f"- Coverage restrictions or conditional gaps detected: {len(restricted)}",
        f"- Operational obligations extracted: {obligations}",
        f"- Decision actions generated: {len(actions)}",
        f"- Semantic review themes clustered: {len(clusters)}",
        f"- Average playbook match confidence: {avg_confidence:.2f}",
        f"- Retrieval evidence accuracy on sample Q&A: {pct(eval_report.qa.retrieval_context_accuracy)}",
        "",
        "## Pain Points Addressed",
        "",
        "- Reviewers do not need to read every clause first; the action register prioritizes what to inspect.",
        "- Legal and compliance teams get owner, business impact, and negotiation ask for each issue.",
        "- Risk teams can compare policies by restricted areas and high-risk clause density.",
        "- Operations teams get a starting obligation tracker for deadlines and duties after policy binding.",
        "- Users can still search and ask questions, but answers remain grounded in retrieved policy evidence.",
        "",
        "## Current Differentiators",
        "",
        "- Rule-assisted semantic playbook matching with variable confidence scores.",
        "- Coverage radar across practical exposure categories.",
        "- Obligation extraction and downloadable trackers.",
        "- Semantic clustering of action themes to reduce duplicated review effort.",
        "- Private evaluation pipeline for defensible resume or case-study metrics.",
        "",
        "## Remaining Gaps Before A Strong Public Demo",
        "",
        "- Use a larger corpus of real or realistic policies; the bundled samples are too small to prove scale.",
        "- Add page-level citations if reviewers need traceability back to exact PDF pages.",
        "- Add human feedback controls, such as mark action resolved, false positive, or assign owner.",
        "- Replace some heuristics with labeled evaluation sets for obligations and coverage gaps.",
        "- Host the Streamlit app on a Python-friendly platform and use Vercel for the portfolio surface.",
        "",
        "## Top Review Themes",
        "",
    ]

    for cluster in clusters[:8]:
        lines.extend(
            [
                f"- {cluster['Theme']}",
                f"  Items: {cluster['Items']}; Documents: {cluster['Documents']}",
                f"  Recommended next step: {cluster['Recommended next step']}",
            ]
        )

    lines.extend(["", "## Owners Detected", "", ", ".join(owners), ""])

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)
    output = "\n".join(lines)
    (output_dir / "project_impact.md").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

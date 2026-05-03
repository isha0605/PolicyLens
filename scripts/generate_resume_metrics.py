from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation import (
    generate_report,
    load_json,
    load_pdf_documents,
    report_to_dict,
    report_to_markdown,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate defensible PolicyLens resume metrics.")
    parser.add_argument("--pdf-dir", default="sample_policies", help="Directory containing policy PDFs.")
    parser.add_argument("--gold-entities", default="evaluation/entity_gold_sample.json")
    parser.add_argument("--search-cases", default="evaluation/search_queries_sample.json")
    parser.add_argument("--qa-cases", default="evaluation/qa_eval_sample.json")
    parser.add_argument("--missed-risks", default="evaluation/missed_risks_sample.json")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--manual-lookup-minutes", type=int, default=15)
    parser.add_argument("--use-llm", action="store_true", help="Call Groq and score generated answers.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = load_pdf_documents(args.pdf_dir)
    if not documents:
        raise SystemExit(f"No PDFs found in {args.pdf_dir}")

    report = generate_report(
        documents=documents,
        gold_entities=load_json(args.gold_entities),
        search_cases=load_json(args.search_cases),
        qa_cases=load_json(args.qa_cases),
        missed_risk_cases=load_json(args.missed_risks),
        top_k=args.top_k,
        manual_baseline_seconds=args.manual_lookup_minutes * 60,
        use_llm=args.use_llm,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resume_metrics.json").write_text(
        json.dumps(report_to_dict(report), indent=2),
        encoding="utf-8",
    )
    (output_dir / "resume_metrics.md").write_text(report_to_markdown(report), encoding="utf-8")

    print(report_to_markdown(report))


if __name__ == "__main__":
    main()

# PolicyLens

PolicyLens is an insurance policy intelligence workspace. The Streamlit app analyzes PDF policies, extracts structured entities, compares clauses semantically, flags risky language, and supports grounded Q&A through Groq's Llama 3 70B model. A separate evaluation CLI generates defensible metrics from labeled data without exposing resume-oriented tooling in the product UI.

## Features

- Upload one or more insurance policy PDFs
- Extract policy entities such as coverage limits, exclusions, premium terms, and risk clauses
- Run semantic similarity search across multiple documents using FAISS and sentence-transformers
- Ask grounded questions over retrieved policy context with Groq `llama3-70b-8192`
- Score ambiguous or high-exposure clauses with a risk heuristic
- Generate a prioritized action register from risk clauses, coverage restrictions, and obligations
- Detect coverage gaps across common exposure areas such as flood, fraud, commercial use, waiting periods, and termination rights
- Extract operational obligations and due windows for post-bind tracking
- Compare policies by entity density, high-risk clauses, and restricted coverage areas
- Download an executive review brief with prioritized clause evidence
- Deploy a Vercel-ready portfolio page from `public/`
- Generate private evaluation metrics from a labeled dataset through the CLI

## Project Structure

```text
policylens/
|-- app.py
|-- requirements.txt
|-- vercel.json
|-- public/
|   |-- index.html
|   `-- styles.css
|-- sample_policies/
|-- evaluation/
|   |-- entity_gold_sample.json
|   |-- search_queries_sample.json
|   |-- qa_eval_sample.json
|   `-- missed_risks_sample.json
|-- scripts/
|   `-- generate_resume_metrics.py
`-- src/
    |-- extractor.py
    |-- ner.py
    |-- similarity.py
    |-- llm.py
    |-- risk_scorer.py
    |-- evaluation.py
    `-- utils.py
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

3. Add your Groq API key to `.env`:

```env
GROQ_API_KEY=your_api_key_here
```

4. Start the app:

```bash
streamlit run app.py
```

## Resume Metric Evaluation

Use the metric generator to turn real project behavior into resume-safe bullets. This is intentionally kept out of the Streamlit UI so the product does not look like a resume-claim generator. The command below runs on the bundled sample PDFs and writes:

- `reports/resume_metrics.md`
- `reports/resume_metrics.json`

```bash
python scripts/generate_resume_metrics.py
```

For your real resume numbers, replace `sample_policies` with a larger PDF corpus and replace the JSON files in `evaluation/` with your manually validated labels, search queries, Q&A checks, and missed-risk examples:

```bash
python scripts/generate_resume_metrics.py --pdf-dir path/to/policies --manual-lookup-minutes 15
```

To score generated Groq answers instead of retrieval evidence only, add:

```bash
python scripts/generate_resume_metrics.py --pdf-dir path/to/policies --use-llm
```

## Vercel Portfolio Deployment

The full PDF analysis app uses Streamlit, FAISS, sentence-transformers, and Python PDF tooling. That stack is better suited to Streamlit Community Cloud, Render, Railway, or a container host.

For Vercel, this repo includes a fast public portfolio surface in `public/`:

```bash
vercel deploy
```

The recommended deployment split is:

- Vercel: public portfolio page and project case study
- Streamlit/Render/Railway: live PDF analysis app
- CLI reports: private evaluation artifacts for resume metrics

## Notes

- The spaCy entity extraction uses a lightweight policy-focused `EntityRuler` plus regex helpers for the requested custom labels.
- Risk scoring is heuristic-based and intended to surface candidate clauses for review, not replace legal analysis.
- The LLM answer is grounded on the top semantic matches returned from the document index.
- Do not copy sample metrics into a resume. Run the evaluation against the actual PDF corpus you want to claim.

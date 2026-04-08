# PolicyLens

PolicyLens is a Streamlit app for analyzing insurance policy PDFs. It extracts policy text, surfaces structured entities, compares clauses semantically, flags risky language, and supports grounded Q&A through Groq's Llama 3 70B model.

## Features

- Upload one or more insurance policy PDFs
- Extract policy entities such as coverage limits, exclusions, premium terms, and risk clauses
- Run semantic similarity search across multiple documents using FAISS and sentence-transformers
- Ask grounded questions over retrieved policy context with Groq `llama3-70b-8192`
- Score ambiguous or high-exposure clauses with a risk heuristic
- Review everything in a clean multi-panel Streamlit UI

## Project Structure

```text
policylens/
├── app.py
├── .env
├── requirements.txt
├── README.md
└── src/
    ├── extractor.py
    ├── ner.py
    ├── similarity.py
    ├── llm.py
    ├── risk_scorer.py
    └── utils.py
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

## Notes

- The spaCy entity extraction uses a lightweight policy-focused `EntityRuler` plus regex helpers for the requested custom labels.
- Risk scoring is heuristic-based and intended to surface candidate clauses for review, not replace legal analysis.
- The LLM answer is grounded on the top semantic matches returned from the document index.

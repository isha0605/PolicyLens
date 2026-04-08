from __future__ import annotations

import os
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.extractor import ExtractedDocument, extract_text_from_pdf
from src.llm import ask_policy_question
from src.ner import extract_entities
from src.risk_scorer import score_risk_clauses
from src.similarity import SearchResult, SimilarityEngine


load_dotenv()

st.set_page_config(page_title="PolicyLens", page_icon="📄", layout="wide")


def render_entity_tables(entities_by_doc: Dict[str, Dict[str, List[str]]]) -> None:
    for doc_name, entities in entities_by_doc.items():
        st.subheader(doc_name)
        rows = []
        for label, values in entities.items():
            if not values:
                continue
            for value in values:
                rows.append({"Entity Type": label, "Value": value})

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No policy entities detected in this document.")


def render_similarity_results(results: List[SearchResult]) -> None:
    if not results:
        st.info("No similar passages found yet.")
        return

    for idx, result in enumerate(results, start=1):
        with st.container(border=True):
            st.markdown(f"**{idx}. {result.document}**")
            st.caption(f"Similarity score: {result.score:.3f}")
            st.write(result.chunk)


def render_risk_results(risk_rows: Dict[str, List[Dict[str, object]]]) -> None:
    for doc_name, items in risk_rows.items():
        st.subheader(doc_name)
        if not items:
            st.success("No materially risky clauses were flagged with the current heuristic rules.")
            continue

        for item in items:
            with st.container(border=True):
                st.markdown(f"**{item['level']} Risk**  |  Score: `{item['score']}`")
                st.write(item["clause"])
                st.caption("Signals: " + ", ".join(item["reasons"]))


def main() -> None:
    st.title("PolicyLens")
    st.caption("Upload insurance policies, extract entities, compare clauses semantically, and ask grounded questions.")

    with st.sidebar:
        st.header("Configuration")
        top_k = st.slider("Semantic results", min_value=3, max_value=10, value=5)
        st.text_input("Groq model", value="llama3-70b-8192", disabled=True)
        groq_ready = bool(os.getenv("GROQ_API_KEY"))
        st.metric("Groq API key loaded", "Yes" if groq_ready else "No")

    uploaded_files = st.file_uploader(
        "Upload one or more policy PDFs",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Add PDF files to begin analysis.")
        return

    documents: List[ExtractedDocument] = []
    for uploaded_file in uploaded_files:
        try:
            documents.append(extract_text_from_pdf(uploaded_file))
        except Exception as exc:
            st.error(f"Failed to read {uploaded_file.name}: {exc}")

    if not documents:
        st.warning("No readable PDFs were uploaded.")
        return

    doc_text_map = {doc.name: doc.text for doc in documents if doc.text}
    if not doc_text_map:
        st.warning("No extractable text was found in the uploaded PDFs.")
        return

    entities_by_doc = {doc.name: extract_entities(doc.text) for doc in documents}
    risk_by_doc = {doc.name: score_risk_clauses(doc.text) for doc in documents}

    similarity_engine = SimilarityEngine()
    indexed_chunks = similarity_engine.build_index(doc_text_map)

    overview_col, stats_col = st.columns([2, 1])
    with overview_col:
        st.subheader("Document Overview")
        st.write(f"Loaded `{len(documents)}` document(s) with `{indexed_chunks}` searchable chunks.")
    with stats_col:
        st.metric("Documents", len(documents))
        st.metric("Searchable chunks", indexed_chunks)

    tab_entities, tab_similarity, tab_qa, tab_risk = st.tabs(
        ["Entity Extraction", "Semantic Search", "LLM Q&A", "Risk Scoring"]
    )

    with tab_entities:
        render_entity_tables(entities_by_doc)

    with tab_similarity:
        query = st.text_input("Search across policy clauses", placeholder="e.g. waiting period for hospitalization")
        if query:
            results = similarity_engine.search(query, k=top_k)
            render_similarity_results(results)
        else:
            st.info("Enter a query to compare passages across all uploaded policies.")

    with tab_qa:
        question = st.text_input("Ask a grounded question", placeholder="What exclusions apply to flood damage?")
        if question:
            results = similarity_engine.search(question, k=top_k)
            with st.expander("Retrieved context", expanded=True):
                render_similarity_results(results)
            st.markdown("**Answer**")
            st.write(ask_policy_question(question, results))
        else:
            st.info("Ask a question and the app will retrieve relevant clauses before sending context to Groq.")

    with tab_risk:
        render_risk_results(risk_by_doc)


if __name__ == "__main__":
    main()

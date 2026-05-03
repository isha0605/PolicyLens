from __future__ import annotations

import os
from html import escape
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.decision_intelligence import enrich_actions_with_playbook, semantic_action_clusters
from src.extractor import ExtractedDocument, extract_text_from_pdf
from src.insights import action_items, coverage_gap_matrix, document_comparison, extract_obligations
from src.llm import ask_policy_question
from src.ner import extract_entities
from src.risk_scorer import score_risk_clauses
from src.similarity import SearchResult, SimilarityEngine


load_dotenv()

st.set_page_config(page_title="PolicyLens", page_icon="PL", layout="wide")


ENTITY_NAMES = {
    "COVERAGE_LIMIT": "Coverage",
    "EXCLUSION": "Exclusion",
    "RISK_CLAUSE": "Risk clause",
    "PREMIUM_TERM": "Premium",
}


def apply_theme() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: #f7f8f5;
                color: #17211b;
            }
            div[data-testid="stSidebar"] {
                background: #101915;
                color: #f7f8f5;
            }
            div[data-testid="stSidebar"] * {
                color: #f7f8f5;
            }
            .block-container {
                padding-top: 2rem;
                max-width: 1320px;
            }
            .hero {
                border: 1px solid #d7ddd3;
                background: #ffffff;
                border-radius: 8px;
                padding: 24px 28px;
                margin-bottom: 18px;
            }
            .hero h1 {
                margin: 0 0 8px 0;
                font-size: 2.25rem;
                line-height: 1.05;
                letter-spacing: 0;
                color: #17211b;
            }
            .hero p {
                margin: 0;
                max-width: 860px;
                color: #4c5a50;
                font-size: 1rem;
            }
            .section-kicker {
                color: #667367;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 6px;
            }
            .clause-card {
                border: 1px solid #d8ded4;
                background: #ffffff;
                border-radius: 8px;
                padding: 16px;
                margin-bottom: 12px;
            }
            .risk-high {
                border-left: 5px solid #bb3e3e;
            }
            .risk-medium {
                border-left: 5px solid #c28a2c;
            }
            .insight-strip {
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 12px;
                margin: 14px 0 20px 0;
            }
            .insight-tile {
                border: 1px solid #d8ded4;
                background: #ffffff;
                border-radius: 8px;
                padding: 16px;
                min-height: 118px;
            }
            .insight-tile b {
                display: block;
                color: #17211b;
                font-size: 1.8rem;
                line-height: 1;
                margin-bottom: 8px;
            }
            .insight-tile span {
                color: #657268;
                display: block;
                font-size: 0.86rem;
                line-height: 1.35;
            }
            .priority-critical {
                border-left: 5px solid #9f2f2f;
            }
            .priority-gap {
                border-left: 5px solid #176f6b;
            }
            .priority-operational {
                border-left: 5px solid #5e6f89;
            }
            .brief-header {
                background: #ffffff;
                border: 1px solid #d8ded4;
                border-radius: 8px;
                padding: 18px;
                margin-bottom: 14px;
            }
            .brief-grid {
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 10px;
                margin-top: 14px;
            }
            .brief-stat {
                background: #f7f8f5;
                border: 1px solid #d8ded4;
                border-radius: 6px;
                padding: 12px;
            }
            .brief-stat b {
                display: block;
                font-size: 1.45rem;
                line-height: 1;
            }
            .brief-section-title {
                margin: 18px 0 10px;
                font-weight: 800;
                color: #17211b;
            }
            .detail-grid {
                display: grid;
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 10px;
                margin-top: 10px;
            }
            .detail-box {
                background: #f7f8f5;
                border: 1px solid #d8ded4;
                border-radius: 6px;
                padding: 10px;
            }
            .detail-box strong {
                display: block;
                font-size: 0.78rem;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                color: #657268;
                margin-bottom: 4px;
            }
            .confidence-pill {
                background: #e8f1ec;
                border: 1px solid #c8d9cf;
                border-radius: 999px;
                color: #176f6b;
                display: inline-block;
                font-size: 0.78rem;
                font-weight: 700;
                padding: 3px 9px;
                margin-left: 6px;
            }
            .muted {
                color: #657268;
                font-size: 0.9rem;
            }
            div[data-testid="stMetric"] {
                background: #ffffff;
                border: 1px solid #d8ded4;
                border-radius: 8px;
                padding: 14px 16px;
            }
            .stTabs [data-baseweb="tab-list"] {
                gap: 6px;
            }
            .stTabs [data-baseweb="tab"] {
                border-radius: 6px;
                padding: 8px 12px;
            }
            @media (max-width: 900px) {
                .insight-strip {
                    grid-template-columns: 1fr;
                }
                .brief-grid {
                    grid-template-columns: 1fr;
                }
                .detail-grid {
                    grid-template-columns: 1fr;
                }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def entity_rows(entities_by_doc: Dict[str, Dict[str, List[str]]]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for doc_name, entities in entities_by_doc.items():
        for label, values in entities.items():
            for value in values:
                rows.append({"Document": doc_name, "Type": ENTITY_NAMES.get(label, label), "Mention": value})
    return rows


def risk_rows(risk_by_doc: Dict[str, List[Dict[str, object]]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for doc_name, risks in risk_by_doc.items():
        for risk in risks:
            rows.append(
                {
                    "Document": doc_name,
                    "Level": risk["level"],
                    "Score": risk["score"],
                    "Signals": ", ".join(risk["reasons"]),
                    "Clause": risk["clause"],
                }
            )
    return sorted(rows, key=lambda row: int(row["Score"]), reverse=True)


def render_empty_state() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="section-kicker">Insurance policy intelligence</div>
            <h1>PolicyLens</h1>
            <p>
                Upload policy PDFs to extract contract entities, surface risky clauses, compare language
                semantically, and ask grounded questions over the source documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Entity classes", "4", "Coverage, exclusions, risk, premium")
    c2.metric("Search mode", "Semantic", "FAISS + sentence embeddings")
    c3.metric("Review output", "Evidence-first", "Clauses stay linked to documents")

    st.info("Upload one or more PDFs in the sidebar to start the analysis workspace.")


def render_similarity_results(results: List[SearchResult]) -> None:
    if not results:
        st.info("No matching passages found.")
        return

    for idx, result in enumerate(results, start=1):
        st.markdown(
            f"""
            <div class="clause-card">
                <strong>{idx}. {escape(result.document)}</strong>
                <div class="muted">Similarity score: {result.score:.3f}</div>
                <p>{escape(result.chunk)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_command_center(
    documents: List[ExtractedDocument],
    indexed_chunks: int,
    entities_by_doc: Dict[str, Dict[str, List[str]]],
    risk_by_doc: Dict[str, List[Dict[str, object]]],
    obligations_by_doc: Dict[str, List[Dict[str, str]]],
    actions: List[Dict[str, str]],
) -> None:
    rows = entity_rows(entities_by_doc)
    risks = risk_rows(risk_by_doc)
    total_pages = sum(len(document.pages) for document in documents)
    high_risk = sum(1 for row in risks if row["Level"] == "High")
    critical_actions = sum(1 for item in actions if item["Priority"] == "Critical")
    obligations = sum(len(items) for items in obligations_by_doc.values())
    playbook_matches = sum(1 for item in actions if item.get("ML match"))

    st.markdown(
        """
        <div class="hero">
            <div class="section-kicker">Review workspace</div>
            <h1>PolicyLens</h1>
            <p>
                A review desk for deciding what to renegotiate, what to track, and where coverage
                may fail before a claim or regulatory review exposes it.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="insight-strip">
            <div class="insight-tile"><b>{len(documents)}</b><span>Documents under review</span></div>
            <div class="insight-tile"><b>{high_risk}</b><span>High-risk clauses requiring legal attention</span></div>
            <div class="insight-tile"><b>{critical_actions}</b><span>Critical next actions identified</span></div>
            <div class="insight-tile"><b>{obligations}</b><span>Operational obligations and deadlines to track</span></div>
            <div class="insight-tile"><b>{playbook_matches}</b><span>Semantic playbook matches with owner and negotiation ask</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Document intake", expanded=False):
        intake_rows = [
            {
                "Document": document.name,
                "Pages": len(document.pages),
                "Characters": len(document.text),
                "Entities": sum(len(values) for values in entities_by_doc.get(document.name, {}).values()),
                "Risk flags": len(risk_by_doc.get(document.name, [])),
                "Obligations": len(obligations_by_doc.get(document.name, [])),
                "Search chunks": indexed_chunks,
            }
            for document in documents
        ]
        st.dataframe(pd.DataFrame(intake_rows), use_container_width=True, hide_index=True)


def render_action_center(actions: List[Dict[str, str]], clusters: List[Dict[str, object]]) -> None:
    if not actions:
        st.success("No priority actions were generated from the uploaded policies.")
        return

    st.markdown("**Decision queue**")
    st.caption("Actions are matched to a semantic risk playbook so each item includes business impact and a concrete review ask.")

    if clusters:
        with st.expander("Review themes detected by semantic clustering", expanded=True):
            st.dataframe(pd.DataFrame(clusters), use_container_width=True, hide_index=True)

    filters = ["All"] + sorted(set(item["Priority"] for item in actions))
    selected = st.selectbox("Filter by priority", filters)
    visible = actions if selected == "All" else [item for item in actions if item["Priority"] == selected]

    for item in visible[:18]:
        css_class = "priority-critical" if item["Priority"] in {"Critical", "High"} else "priority-gap"
        if item["Priority"] == "Operational":
            css_class = "priority-operational"
        st.markdown(
            f"""
            <div class="clause-card {css_class}">
                <strong>{escape(item["Priority"])} | {escape(item["ML match"])}</strong>
                <div class="muted">
                    {escape(item["Document"])} | Owner: {escape(item["Owner"])}
                    <span class="confidence-pill">ML match {escape(item["Match confidence"])}</span>
                </div>
                <div class="detail-grid">
                    <div class="detail-box"><strong>Business impact</strong>{escape(item["Business impact"])}</div>
                    <div class="detail-box"><strong>Recommended next step</strong>{escape(item["Recommended next step"])}</div>
                    <div class="detail-box"><strong>Negotiation ask</strong>{escape(item["Negotiation ask"])}</div>
                    <div class="detail-box"><strong>Routing signals</strong>{escape(item.get("Routing signals", item["Why it matters"]))}</div>
                </div>
                <p>{escape(item["Evidence"])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.download_button(
        "Download action register",
        data=pd.DataFrame(actions).to_csv(index=False),
        file_name="policylens_action_register.csv",
        mime="text/csv",
    )


def render_gap_radar(doc_text_map: Dict[str, str]) -> None:
    rows = coverage_gap_matrix(doc_text_map)
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No coverage signals were detected.")
        return

    restricted = df[df["Status"].isin(["Excluded or restricted", "Conditional / Needs review"])]
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Coverage pressure points**")
        status_counts = df.groupby("Status", as_index=False).size().rename(columns={"size": "Areas"})
        st.bar_chart(status_counts, x="Status", y="Areas", use_container_width=True)
        st.metric("Restricted / conditional areas", len(restricted))
    with c2:
        st.markdown("**Coverage gap matrix**")
        status_filter = st.selectbox("Status", ["All"] + sorted(df["Status"].unique().tolist()))
        visible = df if status_filter == "All" else df[df["Status"] == status_filter]
        st.dataframe(visible, use_container_width=True, hide_index=True)


def render_obligation_tracker(obligations_by_doc: Dict[str, List[Dict[str, str]]]) -> None:
    rows = []
    for doc_name, obligations in obligations_by_doc.items():
        for obligation in obligations:
            rows.append({"Document": doc_name, **obligation})

    if not rows:
        st.info("No operational obligations or deadline language was detected.")
        return

    df = pd.DataFrame(rows)
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Obligation owners**")
        owner_counts = df.groupby("Owner", as_index=False).size().rename(columns={"size": "Obligations"})
        st.bar_chart(owner_counts, x="Owner", y="Obligations", use_container_width=True)
        st.download_button(
            "Download obligation tracker",
            data=df.to_csv(index=False),
            file_name="policylens_obligations.csv",
            mime="text/csv",
        )
    with c2:
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_policy_comparison(
    doc_text_map: Dict[str, str],
    entities_by_doc: Dict[str, Dict[str, List[str]]],
    risk_by_doc: Dict[str, List[Dict[str, object]]],
) -> None:
    rows = document_comparison(doc_text_map, entities_by_doc, risk_by_doc)
    if len(rows) < 2:
        st.info("Upload two or more policies to compare restrictions and risk density.")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        return

    st.markdown("**Policy comparison**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Use this to choose which policy needs deeper legal review or negotiation first.")


def render_risk_workbench(risk_by_doc: Dict[str, List[Dict[str, object]]]) -> None:
    rows = risk_rows(risk_by_doc)
    if not rows:
        st.success("No materially risky clauses were flagged by the current rules.")
        return

    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Risk queue**")
        st.dataframe(
            pd.DataFrame(rows)[["Document", "Level", "Score", "Signals"]],
            use_container_width=True,
            hide_index=True,
        )
    with right:
        st.markdown("**Clause evidence**")
        for row in rows:
            risk_class = "risk-high" if row["Level"] == "High" else "risk-medium"
            st.markdown(
                f"""
                <div class="clause-card {risk_class}">
                    <strong>{escape(str(row["Level"]))} risk | Score {row["Score"]}</strong>
                    <div class="muted">{escape(str(row["Document"]))} | Signals: {escape(str(row["Signals"]))}</div>
                    <p>{escape(str(row["Clause"]))}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_entity_explorer(entities_by_doc: Dict[str, Dict[str, List[str]]]) -> None:
    rows = entity_rows(entities_by_doc)
    if not rows:
        st.info("No policy entities were detected in the uploaded documents.")
        return

    df = pd.DataFrame(rows)
    c1, c2 = st.columns([1, 2])
    with c1:
        selected_type = st.selectbox("Entity type", ["All"] + sorted(df["Type"].unique().tolist()))
        chart_df = df.groupby("Type", as_index=False).size().rename(columns={"size": "Mentions"})
        st.bar_chart(chart_df, x="Type", y="Mentions", use_container_width=True)
    with c2:
        visible = df if selected_type == "All" else df[df["Type"] == selected_type]
        st.dataframe(visible, use_container_width=True, hide_index=True)


def render_executive_brief(
    documents: List[ExtractedDocument],
    entities_by_doc: Dict[str, Dict[str, List[str]]],
    risk_by_doc: Dict[str, List[Dict[str, object]]],
    obligations_by_doc: Dict[str, List[Dict[str, str]]],
    actions: List[Dict[str, str]],
) -> None:
    risks = risk_rows(risk_by_doc)
    entity_count = len(entity_rows(entities_by_doc))
    lines = [
        "# PolicyLens Review Brief",
        "",
        f"Documents reviewed: {len(documents)}",
        f"Entity mentions extracted: {entity_count}",
        f"Risk clauses flagged: {len(risks)}",
        f"Priority actions generated: {len(actions)}",
        f"Obligations detected: {sum(len(items) for items in obligations_by_doc.values())}",
        "",
        "## Next actions",
        "",
    ]

    for item in actions[:10]:
        lines.extend(
            [
                f"- {item['Priority']}: {item.get('ML match', item['Action'])} ({item['Document']})",
                f"  Owner: {item.get('Owner', 'Reviewer')}",
                f"  Business impact: {item.get('Business impact', item['Why it matters'])}",
                f"  Recommended next step: {item.get('Recommended next step', item['Action'])}",
                f"  Negotiation ask: {item.get('Negotiation ask', 'Review clause language')}",
                f"  Evidence: {item['Evidence']}",
                "",
            ]
        )

    lines.extend(
        [
        "## Highest-priority clauses",
        "",
        ]
    )

    for row in risks[:8]:
        lines.extend(
            [
                f"- {row['Level']} risk, score {row['Score']} in {row['Document']}",
                f"  Signals: {row['Signals']}",
                f"  Clause: {row['Clause']}",
                "",
            ]
        )

    brief = "\n".join(lines)
    st.download_button(
        "Download review brief",
        data=brief,
        file_name="policylens_review_brief.md",
        mime="text/markdown",
    )

    obligation_count = sum(len(items) for items in obligations_by_doc.values())
    st.markdown(
        f"""
        <div class="brief-header">
            <div class="section-kicker">Review brief</div>
            <h2>PolicyLens decision summary</h2>
            <p class="muted">A compact view of what needs attention before claim, renewal, or regulatory review.</p>
            <div class="brief-grid">
                <div class="brief-stat"><b>{len(documents)}</b><span>Documents</span></div>
                <div class="brief-stat"><b>{entity_count}</b><span>Entity mentions</span></div>
                <div class="brief-stat"><b>{len(risks)}</b><span>Risk clauses</span></div>
                <div class="brief-stat"><b>{len(actions)}</b><span>Priority actions</span></div>
                <div class="brief-stat"><b>{obligation_count}</b><span>Obligations</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="brief-section-title">Next actions</div>', unsafe_allow_html=True)
    for item in actions[:10]:
        css_class = "priority-critical" if item["Priority"] in {"Critical", "High"} else "priority-gap"
        if item["Priority"] == "Operational":
            css_class = "priority-operational"
        st.markdown(
            f"""
            <div class="clause-card {css_class}">
                <strong>{escape(item["Priority"])} | {escape(item.get("ML match", item["Action"]))}</strong>
                <div class="muted">{escape(item["Document"])} | Owner: {escape(item.get("Owner", "Reviewer"))}</div>
                <div class="detail-grid">
                    <div class="detail-box"><strong>Business impact</strong>{escape(item.get("Business impact", item["Why it matters"]))}</div>
                    <div class="detail-box"><strong>Recommended next step</strong>{escape(item.get("Recommended next step", item["Action"]))}</div>
                </div>
                <p>{escape(item["Evidence"])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="brief-section-title">Highest-priority clauses</div>', unsafe_allow_html=True)
    for row in risks[:8]:
        risk_class = "risk-high" if row["Level"] == "High" else "risk-medium"
        st.markdown(
            f"""
            <div class="clause-card {risk_class}">
                <strong>{escape(str(row["Level"]))} risk | Score {row["Score"]}</strong>
                <div class="muted">{escape(str(row["Document"]))} | Signals: {escape(str(row["Signals"]))}</div>
                <p>{escape(str(row["Clause"]))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    apply_theme()

    with st.sidebar:
        st.title("PolicyLens")
        st.caption("Policy review workspace")
        top_k = st.slider("Evidence results", min_value=3, max_value=10, value=5)
        st.divider()
        st.caption("LLM status")
        groq_ready = bool(os.getenv("GROQ_API_KEY"))
        st.metric("Groq key", "Connected" if groq_ready else "Missing")

        uploaded_files = st.file_uploader(
            "Upload policy PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

    if not uploaded_files:
        render_empty_state()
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

    with st.spinner("Indexing policies and extracting review signals..."):
        entities_by_doc = {doc.name: extract_entities(doc.text) for doc in documents}
        risk_by_doc = {doc.name: score_risk_clauses(doc.text) for doc in documents}
        obligations_by_doc = {doc.name: extract_obligations(doc.text) for doc in documents}
        actions = action_items(doc_text_map, risk_by_doc, obligations_by_doc)
        similarity_engine = SimilarityEngine()
        indexed_chunks = similarity_engine.build_index(doc_text_map)
        actions = enrich_actions_with_playbook(actions, similarity_engine.model)
        clusters = semantic_action_clusters(actions, similarity_engine.model)

    render_command_center(documents, indexed_chunks, entities_by_doc, risk_by_doc, obligations_by_doc, actions)

    tab_actions, tab_risk, tab_gaps, tab_obligations, tab_compare, tab_search, tab_qa, tab_entities, tab_brief = st.tabs(
        [
            "Action Center",
            "Risk Workbench",
            "Coverage Radar",
            "Obligation Tracker",
            "Policy Compare",
            "Semantic Search",
            "Grounded Q&A",
            "Entity Explorer",
            "Review Brief",
        ]
    )

    with tab_actions:
        render_action_center(actions, clusters)

    with tab_risk:
        render_risk_workbench(risk_by_doc)

    with tab_gaps:
        render_gap_radar(doc_text_map)

    with tab_obligations:
        render_obligation_tracker(obligations_by_doc)

    with tab_compare:
        render_policy_comparison(doc_text_map, entities_by_doc, risk_by_doc)

    with tab_search:
        query = st.text_input("Search policy evidence", placeholder="e.g. termination after fraud")
        if query:
            render_similarity_results(similarity_engine.search(query, k=top_k))
        else:
            st.info("Search by concept, risk, exclusion, premium language, or coverage term.")

    with tab_qa:
        question = st.text_input("Ask a policy question", placeholder="What exclusions apply to flood damage?")
        if question:
            results = similarity_engine.search(question, k=top_k)
            with st.expander("Retrieved evidence", expanded=True):
                render_similarity_results(results)
            st.markdown("**Grounded answer**")
            st.write(ask_policy_question(question, results))
        else:
            st.info("Ask a question and PolicyLens will retrieve source clauses before answering.")

    with tab_entities:
        render_entity_explorer(entities_by_doc)

    with tab_brief:
        render_executive_brief(documents, entities_by_doc, risk_by_doc, obligations_by_doc, actions)


if __name__ == "__main__":
    main()

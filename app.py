
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_processor import (
    load_transactions,
    preprocess_transactions,
    get_analysis_data,
)
from modules.duplicate_detector import detect_duplicate_payments
from modules.splitting_detector import detect_payment_splitting
from modules.anomaly_detector import detect_behavioural_anomalies
from modules.relationship_analyzer import analyze_shared_bank_accounts
from modules.risk_scoring import build_risk_scores
from modules.case_generator import generate_investigation_cases
from modules.ai_explainer import explain_case

from rag.pdf_loader import extract_pdf_pages
from rag.chunker import create_chunks
from rag.rag_engine import AuditLensRAG


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AuditLens",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 AuditLens AI")
st.subheader("Intelligent Financial Audit & Investigation Copilot")

st.markdown(
    "An AI-powered audit investigation platform combining "
    "financial risk analytics, machine learning, relationship analysis "
    "and policy-grounded AI assistance."
)

st.info(
    "AuditLens identifies potential risk indicators for human review. "
    "It does not establish fraud or make final compliance decisions."
)


# ==========================================================
# SESSION STATE
# ==========================================================

if "auditlens_rag" not in st.session_state:
    st.session_state.auditlens_rag = None

if "auditlens_chat" not in st.session_state:
    st.session_state.auditlens_chat = []


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:
    st.header("AuditLens Controls")

    st.subheader("Transaction Data")

    uploaded = st.file_uploader(
        "Upload transactions",
        type=["csv", "xlsx", "xls"],
        key="transaction_upload",
    )

    use_sample = st.checkbox(
        "Use included synthetic sample",
        value=uploaded is None,
    )

    st.divider()

    st.subheader("Detection Settings")

    contamination = st.slider(
        "Isolation Forest contamination",
        0.01,
        0.10,
        0.02,
        0.01,
    )

    window_hours = st.selectbox(
        "Payment splitting time window",
        [24, 48, 72],
        index=0,
    )

    st.divider()

    st.caption("AuditLens AI | Prototype demonstration")


# ==========================================================
# LOAD AND ANALYZE TRANSACTIONS
# ==========================================================

try:

    if uploaded is not None:
        raw = load_transactions(uploaded)
        source_label = uploaded.name

    elif use_sample:
        sample_path = (
            Path(__file__).parent
            / "data"
            / "synthetic_transactions.csv"
        )

        if not sample_path.exists():
            st.error(
                "Synthetic dataset not found. "
                "Run python data/generate_data.py"
            )
            st.stop()

        raw = pd.read_csv(sample_path)
        source_label = "Included synthetic sample"

    else:
        st.warning(
            "Upload a transaction dataset or select the synthetic sample."
        )
        st.stop()

    clean, quality = preprocess_transactions(raw)
    analysis = get_analysis_data(clean)

    with st.spinner("Running AuditLens detection engines..."):

        duplicates = detect_duplicate_payments(analysis)

        splitting = detect_payment_splitting(
            analysis,
            window_hours=window_hours,
        )

        anomalies = detect_behavioural_anomalies(
            analysis,
            contamination=contamination,
        )

        shared_accounts = analyze_shared_bank_accounts(analysis)

        risk_scores = build_risk_scores(
            duplicates,
            splitting,
            anomalies,
        )

        cases = generate_investigation_cases(
            duplicates,
            splitting,
            anomalies,
            risk_scores,
        )

    st.success(
        f"Successfully analyzed {len(clean):,} valid transactions "
        f"from {source_label}."
    )


    # ======================================================
    # DASHBOARD TABS
    # ======================================================

    tabs = st.tabs([
        "Overview",
        "Transactions",
        "Detection Findings",
        "Investigation Cases",
        "Relationships",
        "Data Quality",
        "AI Audit Copilot",
    ])


    # ======================================================
    # TAB 1: OVERVIEW
    # ======================================================

    with tabs[0]:

        st.header("Audit Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Transactions Analyzed",
            f"{len(analysis):,}",
        )

        c2.metric(
            "Duplicate Candidates",
            len(duplicates),
        )

        c3.metric(
            "Splitting Patterns",
            len(splitting),
        )

        c4.metric(
            "Behavioural Anomalies",
            len(anomalies),
        )

        st.divider()

        st.subheader("Investigation Cases")

        if not cases.empty:

            display_columns = [
                "case_id",
                "vendor_name",
                "finding_count",
                "finding_types",
                "case_priority_score",
                "priority",
            ]

            st.dataframe(
                cases[display_columns],
                use_container_width=True,
            )

            fig = px.histogram(
                cases,
                x="priority",
                title="Investigation Cases by Priority",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:
            st.info("No investigation cases were generated.")


    # ======================================================
    # TAB 2: TRANSACTIONS
    # ======================================================

    with tabs[1]:

        st.header("Transaction Explorer")

        search = st.text_input(
            "Search vendor, invoice or transaction ID"
        )

        view = clean.copy()

        if search:

            mask = (
                view["vendor_name"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False,
                )
                |
                view["invoice_id"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False,
                )
                |
                view["transaction_id"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False,
                )
            )

            view = view[mask]

        view = view.drop(
            columns=[
                "ground_truth_duplicate",
                "ground_truth_splitting",
                "ground_truth_anomaly",
            ],
            errors="ignore",
        )

        st.dataframe(
            view,
            use_container_width=True,
            height=450,
        )


    # ======================================================
    # TAB 3: DETECTION FINDINGS
    # ======================================================

    with tabs[2]:

        st.header("Detection Findings")

        st.subheader("Duplicate Payment Candidates")

        st.dataframe(
            duplicates,
            use_container_width=True,
        )

        st.download_button(
            "Download Duplicate Findings",
            duplicates.to_csv(index=False),
            "duplicate_findings.csv",
            "text/csv",
        )

        st.divider()

        st.subheader("Payment Splitting Indicators")

        splitting_display = splitting.drop(
            columns=["transaction_ids"],
            errors="ignore",
        )

        st.dataframe(
            splitting_display,
            use_container_width=True,
        )

        if not splitting.empty:

            st.download_button(
                "Download Splitting Findings",
                splitting.to_csv(index=False),
                "splitting_findings.csv",
                "text/csv",
            )

        st.divider()

        st.subheader("Behavioural Anomaly Candidates")

        st.dataframe(
            anomalies,
            use_container_width=True,
        )

        if not anomalies.empty:

            st.download_button(
                "Download Anomaly Findings",
                anomalies.to_csv(index=False),
                "anomaly_findings.csv",
                "text/csv",
            )


    # ======================================================
    # TAB 4: INVESTIGATION CASES
    # ======================================================

    with tabs[3]:

        st.header("Investigation Workspace")

        if cases.empty:

            st.info("No investigation cases available.")

        else:

            selected_id = st.selectbox(
                "Select an investigation case",
                cases["case_id"].tolist(),
            )

            case = cases[
                cases["case_id"] == selected_id
            ].iloc[0].to_dict()

            st.subheader(
                f"{case['case_id']} — {case['vendor_name']}"
            )

            st.metric(
                "Heuristic Priority Score",
                case["case_priority_score"],
                case["priority"],
            )

            st.write(
                "**Finding Categories:**",
                case["finding_types"],
            )

            st.markdown("**Evidence**")

            for evidence in case["evidence"]:
                st.markdown(f"- {evidence}")

            st.markdown("**Recommended Verification Steps**")

            for step in case["recommended_checks"]:
                st.markdown(f"- {step}")

            st.markdown("**Evidence-Based Explanation**")

            st.text(explain_case(case))

        case_export = cases.drop(
            columns=["evidence", "recommended_checks"],
            errors="ignore",
        )

        st.download_button(
            "Download Investigation Case Register",
            case_export.to_csv(index=False),
            "investigation_cases.csv",
            "text/csv",
        )


    # ======================================================
    # TAB 5: RELATIONSHIPS
    # ======================================================

    # ======================================================
# TAB 5: RELATIONSHIPS
# ======================================================

    with tabs[4]:

        st.header("Vendor Relationship Intelligence")

        st.caption(
            "Shared bank accounts may indicate relationships "
            "that require verification. They do not prove misconduct."
        )

        st.dataframe(
            shared_accounts,
            use_container_width=True,
        )

        if not shared_accounts.empty:

            st.download_button(
                "Download Relationship Findings",
                shared_accounts.to_csv(index=False),
                "relationship_findings.csv",
                "text/csv",
            )

        


    # ======================================================
    # TAB 6: DATA QUALITY
    # ======================================================

    with tabs[5]:

        st.header("Data Quality Report")

        st.json(quality)

        st.markdown("**Required Transaction Fields**")

        st.write(
            "transaction_id, invoice_id, vendor_id, vendor_name, "
            "amount, transaction_date, approval_limit, purchase_order_id"
        )


    # ======================================================
    # TAB 7: AI AUDIT COPILOT
    # ======================================================

    with tabs[6]:

        st.header("AI Audit Copilot")

        st.write(
            "Ask questions about procurement policies, "
            "transaction risks and investigation cases."
        )

        st.info(
            "The Copilot retrieves relevant policy passages and "
            "uses Gemini to explain their relevance to audit findings."
        )

        st.subheader("Policy Document Library")

        policy_files = st.file_uploader(
            "Upload procurement or financial policy PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key="auditlens_policy_upload",
        )

        if st.button(
            "Process Policy Documents",
            type="primary",
            key="process_auditlens_policy",
        ):

            if not policy_files:

                st.warning("Upload at least one policy PDF.")

            else:

                try:

                    with st.spinner(
                        "Extracting policy text and building the search index..."
                    ):

                        all_pages = extract_pdf_pages(policy_files)

                        chunks = create_chunks(all_pages)

                        if not chunks:
                            raise ValueError("No policy text chunks were generated.")

                        assistant = AuditLensRAG()
                        assistant.index_documents(chunks)

                        st.session_state.auditlens_rag = assistant
                        st.session_state.auditlens_chat = []

                        st.session_state.auditlens_policy_names = [
                            getattr(pdf, "name", "Policy document")
                            for pdf in policy_files
                        ]

                    st.success(
                        f"Successfully indexed {len(chunks)} policy passages."
                    )

                except Exception as exc:

                    st.error(
                        f"Could not process policy documents: {exc}"
                    )

        if st.session_state.auditlens_rag is not None:

            st.success("Policy knowledge base is ready.")

            if st.session_state.get("auditlens_policy_names"):

                st.caption(
                    "Indexed documents: "
                    + ", ".join(
                        st.session_state.auditlens_policy_names
                    )
                )

        st.divider()

        # Automatically construct audit context
        audit_context = {
            "transactions_analyzed": len(analysis),

            "duplicate_candidate_count": len(duplicates),

            "payment_splitting_pattern_count": len(splitting),

            "behavioural_anomaly_count": len(anomalies),

            "shared_bank_account_finding_count": len(shared_accounts),

            "investigation_case_count": len(cases),

            "investigation_cases": (
                cases.head(10).to_dict(orient="records")
                if not cases.empty else []
            ),

            "duplicate_examples": (
                duplicates.head(5).to_dict(orient="records")
                if not duplicates.empty else []
            ),

            "splitting_examples": (
                splitting.head(5)
                .drop(columns=["transaction_ids"], errors="ignore")
                .to_dict(orient="records")
                if not splitting.empty else []
            ),

            "anomaly_examples": (
                anomalies.head(5).to_dict(orient="records")
                if not anomalies.empty else []
            ),

            "shared_account_examples": (
                shared_accounts.head(5).to_dict(orient="records")
                if not shared_accounts.empty else []
            ),
        }

        case_context = json.dumps(
            audit_context,
            default=str,
            indent=2,
        )

        st.caption(
            "Current transaction findings and investigation cases "
            "are automatically supplied as audit context."
        )

        # Clear chat
        col1, col2 = st.columns([5, 1])

        with col2:

            if st.button("Clear Chat"):

                st.session_state.auditlens_chat = []
                st.rerun()

        if st.session_state.auditlens_rag is None:

            st.warning(
                "Upload and process your policy PDFs to activate "
                "the AI Audit Copilot."
            )
            question = None

        else:
            # Keep the question box above the conversation history.
            question = st.chat_input(
                "Ask about approval limits, duplicate payments, "
                "splitting patterns or investigation cases..."
            )

        # Display previous conversation below the question box.
        for message in st.session_state.auditlens_chat:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if question:

                st.session_state.auditlens_chat.append({
                    "role": "user",
                    "content": question,
                })

                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):

                    try:

                        with st.spinner(
                            "Retrieving policy evidence and analyzing findings..."
                        ):

                            result = st.session_state.auditlens_rag.ask(
                                question,
                                case_context=case_context,
                            )

                        answer = result["answer"]

                        st.markdown(answer)

                        st.markdown("**Retrieved Policy References**")

                        source_lines = []

                        for source in result["sources"]:

                            source_line = (
                                f"- {source['source']} — "
                                f"Page {source['page']}"
                            )

                            source_lines.append(source_line)

                            st.caption(source_line)

                        stored_answer = answer

                        if source_lines:

                            stored_answer += (
                                "\n\n**Retrieved Policy References**\n"
                                + "\n".join(source_lines)
                            )

                        st.session_state.auditlens_chat.append({
                            "role": "assistant",
                            "content": stored_answer,
                        })

                    except Exception as exc:

                        st.error(
                            f"Copilot could not generate an answer: {exc}"
                        )


except Exception as exc:

    st.error(f"Could not process this dataset: {exc}")
    st.exception(exc)

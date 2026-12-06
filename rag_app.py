
import streamlit as st

from rag.pdf_loader import extract_pdf_pages
from rag.chunker import create_chunks
from rag.rag_engine import AuditLensRAG


st.set_page_config(
    page_title="AuditLens Copilot",
    page_icon="🔎",
    layout="wide"
)

st.title("AuditLens AI")
st.subheader("Intelligent Financial Audit & Investigation Copilot")

st.write(
    "Upload financial policies, retrieve relevant requirements, "
    "and ask AI to explain their relevance to audit findings."
)

st.info(
    "AuditLens provides investigation support. "
    "It does not determine fraud or make final compliance decisions."
)

if "rag_assistant" not in st.session_state:
    st.session_state.rag_assistant = None

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "messages" not in st.session_state:
    st.session_state.messages = []


st.sidebar.header("Policy Document Library")

uploaded_files = st.sidebar.file_uploader(
    "Upload policy PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button("Process Policy Documents", type="primary"):
    if not uploaded_files:
        st.sidebar.error("Upload at least one PDF.")
    else:
        try:
            with st.spinner("Extracting and indexing policy documents..."):
                pages = extract_pdf_pages(uploaded_files)
                chunks = create_chunks(pages)

                assistant = AuditLensRAG()
                assistant.index_documents(chunks)

                st.session_state.rag_assistant = assistant
                st.session_state.indexed_files = [
                    file.name for file in uploaded_files
                ]
                st.session_state.messages = []

            st.sidebar.success(
                f"Indexed {len(chunks)} policy chunks "
                f"from {len(uploaded_files)} documents."
            )

        except Exception as error:
            st.sidebar.error(str(error))


if st.session_state.rag_assistant:
    st.success(
        "Policy knowledge base is ready: "
        + ", ".join(st.session_state.indexed_files)
    )

    st.markdown("### Investigation context")

    case_context = st.text_area(
        "Paste an AuditLens investigation finding (optional)",
        placeholder=(
            "Example: Three payments of ₹85,000 were made "
            "to the same vendor under the same purchase order "
            "within 24 hours."
        ),
        height=110
    )

    st.markdown("### Ask AuditLens Copilot")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Ask about approval limits, procurement rules, or an audit finding..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving policy evidence and generating answer..."):
                    result = st.session_state.rag_assistant.ask(
                        question=question,
                        case_context=case_context
                    )

                st.markdown(result["answer"])

                st.markdown("#### Retrieved policy references")

                for source in result["sources"]:
                    with st.expander(
                        f"{source['source']} — Page {source['page']}"
                    ):
                        st.write(source["text"])
                        st.caption(
                            f"Retrieval similarity: "
                            f"{source['similarity']:.3f}"
                        )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"]
                })

            except Exception as error:
                st.error(f"Could not generate answer: {error}")

else:
    st.warning(
        "Upload your policy PDFs in the sidebar and click "
        "'Process Policy Documents' to start."
    )

    st.markdown(
        """
        **What this copilot can help with**

        - Understand financial approval requirements.
        - Retrieve relevant procurement policy sections.
        - Relate policy requirements to transaction findings.
        - Suggest evidence an auditor should verify.
        """
    )

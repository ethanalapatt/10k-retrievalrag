"""Streamlit workspace for asking questions about SEC filings and research PDFs."""

import logging
import re
import sys

import pymupdf
import streamlit as st
from openai import AuthenticationError, RateLimitError

from src.config import config
from src.ingest import create_ingester
from src.query import create_query_manager
from src.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)
QUESTIONS = (
    "What are the main risks?",
    "Summarize the financial results.",
    "What priorities does management describe?",
)
DOCUMENT_TYPES = ("10-K", "SEC filing", "Research paper", "Other")


def sample_pdf() -> bytes:
    """Build a small, explicitly fictional document for the first-run workflow."""
    pages = (
        (
            "Northstar Components | FY 2025",
            "Fictional sample filing\n\n"
            "Revenue increased from $100 million in fiscal 2024 to $120 million "
            "in fiscal 2025. The company reported $18 million in operating income "
            "for fiscal 2025.",
        ),
        (
            "Risk factors",
            "The company relies on one supplier for a key component. "
            "A disruption at that supplier could delay production. "
            "Management plans to qualify a second supplier in fiscal 2026.",
        ),
    )
    with pymupdf.open() as pdf:
        for title, body in pages:
            page = pdf.new_page()
            page.insert_text((54, 65), title, fontsize=20)
            page.insert_textbox(pymupdf.Rect(54, 100, 540, 320), body, fontsize=12)
        return pdf.tobytes()


def document_label(document_id, documents):
    if document_id is None:
        return "All documents"
    metadata = documents[document_id]
    label = metadata.get("filename") or document_id
    if metadata.get("fiscal_year"):
        label += f" · FY {metadata['fiscal_year']}"
    if sum(1 for doc in documents.values() if doc.get("filename") == metadata.get("filename")) > 1:
        label += f" · {document_id.rsplit('_', 1)[-1]}"
    return label


def show_error(error, action):
    if isinstance(error, AuthenticationError):
        st.error("OpenAI rejected the API key. Check OPENAI_API_KEY in .env.")
    elif isinstance(error, RateLimitError):
        st.error("OpenAI returned a rate or quota limit. Check your usage or try again.")
    elif isinstance(error, pymupdf.FileDataError):
        st.error("The PDF could not be opened. Choose an intact PDF and try again.")
    elif isinstance(error, ValueError):
        st.error(str(error))
    else:
        logger.exception("Unable to %s", action)
        st.error(f"Unable to {action}. Check the server log for details and try again.")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"View sources ({len(sources)})"):
        for source in sources:
            metadata = source["metadata"]
            filename = metadata.get("filename") or metadata.get("document_id") or "Document"
            st.text(f"[{source['source_id']}] {filename}")
            location = (
                f"PDF page {metadata['page']}"
                if metadata.get("page")
                else "Page unavailable for this upload"
            )
            st.caption(f"{location} · Similarity {source['relevance_score']:.2f}")
            st.text(source.get("text") or source["text_preview"])


def open_documents():
    st.session_state.workspace = "Documents"


def research_workspace(documents):
    if not documents:
        st.info("Add a text-based PDF to start asking questions.")
        st.button("Open documents", type="primary", on_click=open_documents)
        return

    scope, actions = st.columns([3, 1], vertical_alignment="bottom")
    with scope:
        selected = st.selectbox(
            "Search scope",
            [None, *documents],
            format_func=lambda document_id: document_label(document_id, documents),
        )

    conversations = st.session_state.setdefault("conversations", {})
    history = conversations.setdefault(selected, [])
    session_id = selected if selected is not None else ""
    with actions:
        if st.button("Clear conversation", disabled=not history, width="stretch"):
            history.clear()
            if "query_manager" in st.session_state:
                st.session_state.query_manager.engine.clear_conversation(session_id)
            st.rerun()

    if not history:
        st.subheader("Explore your documents")
        st.caption(
            "Ask about results, risks, or strategy. Open the cited excerpts to verify the details."
        )
    for exchange in history:
        with st.chat_message("user"):
            st.text(exchange["question"])
        with st.chat_message("assistant"):
            # Streamlit also uses dollar signs to delimit inline math.
            answer = re.sub(r"(?<!\\)\$(?=\s*\d)", r"\\$", exchange["answer"])
            st.markdown(answer)
            show_sources(exchange["sources"])

    quick_question = None
    if not history:
        columns = st.columns(len(QUESTIONS))
        for column, suggestion in zip(columns, QUESTIONS):
            if column.button(suggestion, disabled=not config.openai_api_key, width="stretch"):
                quick_question = suggestion

    summarize = selected is not None and st.button(
        "Summarize this document", disabled=not config.openai_api_key
    )
    question = st.chat_input("Ask a question about your PDFs", disabled=not config.openai_api_key)
    if question or quick_question or summarize:
        question = (question or quick_question or "Summarize this document.").strip()
        if not question:
            return
        try:
            with st.spinner("Retrieving evidence and writing an answer…"):
                if "query_manager" not in st.session_state:
                    st.session_state.query_manager = create_query_manager()
                manager = st.session_state.query_manager
                if summarize:
                    result = manager.get_document_summary(selected)
                    result = {
                        "question": question,
                        "answer": result["summary"],
                        "sources": result["sources"],
                    }
                else:
                    result = manager.chat(question, session_id=session_id, document_filter=selected)
            history.append(result)
            st.rerun()
        except Exception as error:
            show_error(error, "answer the question")


def document_library(documents):
    upload, library = st.columns([1, 1], gap="large")
    with upload:
        st.subheader("Index a PDF")
        st.caption("Use a PDF with selectable text. Maximum upload size is 50 MB.")
        upload_key = st.session_state.get("upload_key", 0)
        uploaded = st.file_uploader("PDF file", type=["pdf"], key=f"pdf-{upload_key}")
        with st.form(f"document-upload-{upload_key}"):
            kind = st.selectbox("Document type", DOCUMENT_TYPES)
            ticker_col, year_col = st.columns(2)
            with ticker_col:
                ticker = st.text_input("Ticker (optional)", placeholder="AAPL", max_chars=12)
            with year_col:
                year = st.text_input("Fiscal year (optional)", placeholder="2025", max_chars=4)
            submitted = st.form_submit_button(
                "Index document",
                type="primary",
                disabled=uploaded is None or not config.openai_api_key,
            )

        if submitted:
            if uploaded is None:
                st.warning("Choose a PDF to index.")
            elif year.strip() and (
                len(year.strip()) != 4 or not year.strip().isascii() or not year.strip().isdigit()
            ):
                st.warning("Enter a four-digit fiscal year.")
            else:
                metadata = {
                    "document_type": kind,
                    "ticker": ticker.strip().upper() or None,
                    "fiscal_year": year.strip() or None,
                }
                try:
                    with st.spinner("Extracting text and embedding passages…"):
                        document_id = create_ingester().process_uploaded_file(uploaded, metadata)
                    st.session_state["notice"] = (
                        f"{uploaded.name} is already indexed."
                        if document_id in documents
                        else f"Indexed {uploaded.name}. You can now ask questions about it."
                    )
                    st.session_state["upload_key"] = upload_key + 1
                    st.rerun()
                except Exception as error:
                    show_error(error, "index the PDF")

        st.download_button(
            "Download a sample filing",
            data=sample_pdf(),
            file_name="northstar-sample-10k.pdf",
            mime="application/pdf",
        )

    with library:
        st.subheader("Indexed documents")
        if not documents:
            st.info("Your indexed PDFs will appear here.")
            return
        for document_id, metadata in documents.items():
            with st.container(border=True):
                st.text(document_label(document_id, documents))
                details = " · ".join(
                    metadata[key] for key in ("document_type", "ticker") if metadata.get(key)
                )
                if details:
                    st.caption(details)
        with st.expander("Remove an indexed document"):
            selected = st.selectbox(
                "Document to remove",
                list(documents),
                format_func=lambda document_id: document_label(document_id, documents),
            )
            st.caption("This deletes the indexed passages and extracted text for the selected PDF.")
            if st.button("Remove document", key="remove-document"):
                try:
                    removed = create_ingester().remove_document(selected)
                    conversations = st.session_state.get("conversations", {})
                    # Corpus-wide answers can contain excerpts from the removed document.
                    for scope in (selected, None):
                        conversations.pop(scope, None)
                        if "query_manager" in st.session_state:
                            st.session_state.query_manager.engine.clear_conversation(scope or "")
                    st.session_state["notice"] = (
                        f"Removed {document_label(selected, documents)}."
                        if removed
                        else "That document was already removed."
                    )
                    st.rerun()
                except Exception as error:
                    show_error(error, "remove the document")


def main():
    st.set_page_config(page_title="AI Research Copilot", page_icon="📑", layout="wide")
    st.title("AI Research Copilot")
    st.caption(
        "Ask questions about 10-K filings and research PDFs. Verify answers against the cited pages."
    )

    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    if not config.openai_api_key:
        st.info("Add OPENAI_API_KEY to .env and restart to index PDFs and generate answers.")

    try:
        stats = VectorStoreManager().get_stats()
    except Exception:
        logger.exception("Unable to open the document index")
        st.error("The document index could not be read. Check the server log and VECTOR_DB_PATH.")
        return
    docs_metric, chunks_metric, model_metric = st.columns(3)
    docs_metric.metric("Indexed documents", stats["unique_documents"])
    chunks_metric.metric("Searchable passages", stats["total_chunks"])
    model_metric.metric("Answer model", config.llm_model)

    view = st.radio(
        "Workspace",
        ["Research", "Documents"],
        horizontal=True,
        label_visibility="collapsed",
        key="workspace",
    )
    if view == "Documents":
        document_library(stats["documents"])
    else:
        research_workspace(stats["documents"])


def launch():
    """Start Streamlit from the installed console command."""
    from streamlit.web.cli import main as streamlit_main

    sys.argv[1:1] = ["run", __file__]
    streamlit_main()


if __name__ == "__main__":
    main()

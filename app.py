"""Streamlit entry point for the Production-Ready Multiple-PDF RAG AI Assistant."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import streamlit as st

from config import (
    AppConfig,
    format_user_friendly_error,
    get_config,
    get_google_api_key,
)
from document_manager import BatchProcessResult, DocumentManager, DocumentRecord
from pdf_processor import format_file_size
from rag_engine import (
    RAGResponse,
    answer_question,
    build_followup_suggestions,
    build_suggested_questions,
    create_gemini_models,
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PDF AI ASSISTANT",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle, theme-compatible CSS for clean spacing, cards, and citation badges
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .app-header {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(16, 185, 129, 0.06));
        margin-bottom: 1rem;
    }
    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.02em;
    }
    .app-subtitle {
        font-size: 0.98rem;
        opacity: 0.85;
        margin-top: 0.25rem;
        margin-bottom: 0;
    }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.3);
    }
    .status-ready {
        background-color: rgba(16, 185, 129, 0.14);
        color: #10b981;
        border-color: rgba(16, 185, 129, 0.4);
    }
    .status-empty {
        background-color: rgba(245, 158, 11, 0.14);
        color: #f59e0b;
        border-color: rgba(245, 158, 11, 0.4);
    }
    .source-card {
        padding: 0.75rem 0.9rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background-color: rgba(128, 128, 128, 0.05);
        margin-bottom: 0.6rem;
    }
    .cited-badge {
        display: inline-block;
        padding: 0.1rem 0.45rem;
        border-radius: 0.35rem;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(37, 99, 235, 0.15);
        color: #3b82f6;
        margin-left: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# SESSION & RESOURCE INITIALIZATION
# ==========================================


def _init_session_state() -> None:
    """Initialize Streamlit session state keys safely."""
    defaults: Dict[str, Any] = {
        "messages": [],
        "index": None,
        "records": {},
        "storage_initialized": False,
        "storage_warning": None,
        "uploader_key": 0,
        "last_batch_result": None,
        "pending_question": None,
        "similarity_top_k": 4,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource(show_spinner=False)
def _get_cached_models(api_key: str, embedding_model: str, llm_model: str):
    """Cache Gemini clients across Streamlit reruns (never stores key in UI)."""
    cfg = AppConfig(embedding_model=embedding_model, llm_model=llm_model)
    return create_gemini_models(api_key=api_key, config=cfg)


def _ensure_knowledge_base_loaded(
    doc_manager: DocumentManager,
    embed_model: Any,
) -> None:
    """Load persisted vector index from storage once per session."""
    if st.session_state.storage_initialized:
        return
    try:
        index, records, warning = doc_manager.load_knowledge_base(embed_model)
        st.session_state.index = index
        st.session_state.records = records
        st.session_state.storage_warning = warning
    except Exception as exc:
        st.session_state.index = None
        st.session_state.records = {}
        st.session_state.storage_warning = format_user_friendly_error(
            exc, context="Failed to load saved storage"
        )
    finally:
        st.session_state.storage_initialized = True


# ==========================================
# UI HELPERS
# ==========================================


def display_sources(sources: List[Dict[str, Any]]) -> None:
    """Render numbered citation sources cleanly underneath an AI answer."""
    if not sources:
        return

    cited_count = sum(1 for src in sources if src.get("cited_in_answer"))
    label = f"📚 View Retrieved Sources ({len(sources)})"
    if cited_count > 0:
        label = f"📚 View Retrieved Sources ({len(sources)} • {cited_count} cited)"

    with st.expander(label, expanded=False):
        for src in sources:
            num = src.get("source_number", "?")
            filename = html.escape(str(src.get("filename", "Unknown PDF")))
            page = html.escape(str(src.get("page", "Not available")))
            score = src.get("score")
            score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
            cited_badge = (
                '<span class="cited-badge">Cited in answer</span>'
                if src.get("cited_in_answer")
                else ""
            )

            st.markdown(
                f'<div class="source-card">'
                f"<strong>Source [{num}]</strong> {cited_badge}<br/>"
                f"<small>📄 <strong>File:</strong> {filename} &nbsp;|&nbsp; "
                f"📖 <strong>Page:</strong> {page} &nbsp;|&nbsp; "
                f"🎯 <strong>Similarity:</strong> {score_str}</small>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.text(src.get("content", ""))


def _serialize_sources(rag_response: RAGResponse) -> List[Dict[str, Any]]:
    """Convert CitationSource dataclasses into session-serializable dicts."""
    return [
        {
            "source_number": s.source_number,
            "filename": s.filename,
            "page": s.page,
            "score": s.score,
            "content": s.content,
            "cited_in_answer": s.cited_in_answer,
        }
        for s in rag_response.sources
    ]


def _render_batch_result(batch_result: Optional[BatchProcessResult]) -> None:
    """Display per-file feedback from the most recent PDF upload batch."""
    if not batch_result or not batch_result.outcomes:
        return

    for outcome in batch_result.outcomes:
        if outcome.status in {"added", "updated"}:
            st.success(f"✅ {outcome.message}")
        elif outcome.status == "skipped_duplicate":
            st.info(f"ℹ️ {outcome.message}")
        else:
            st.error(f"❌ {outcome.message}")


# ==========================================
# SIDEBAR: UPLOAD & DOCUMENT MANAGEMENT
# ==========================================


def render_sidebar(
    cfg: AppConfig,
    doc_manager: DocumentManager,
    embed_model: Any,
) -> None:
    """Render sidebar navigation, PDF upload, document management, and settings."""
    with st.sidebar:
        st.header("📂 Knowledge Base")

        records: Dict[str, DocumentRecord] = st.session_state.records
        doc_count = len(records)

        if st.session_state.index is not None and doc_count > 0:
            st.markdown(
                '<span class="status-pill status-ready">● Knowledge Base Ready</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill status-empty">● No PDFs Indexed</span>',
                unsafe_allow_html=True,
            )

        st.divider()

        # 1. PDF Upload Section
        st.subheader("1. Upload PDFs")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            help=f"Max {cfg.max_file_size_bytes // (1024 * 1024)} MB per PDF. Duplicates are skipped automatically.",
        )

        if uploaded_files:
            st.caption(f"Selected {len(uploaded_files)} file(s) ready to process.")

        if st.button(
            "⚙️ Process PDFs",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        ):
            file_payload = [(f.name, f.getvalue()) for f in uploaded_files]
            progress_bar = st.progress(0, text="Starting PDF processing...")

            def _on_progress(done: int, total: int, status_text: str) -> None:
                pct = int((done / max(total, 1)) * 100)
                progress_bar.progress(min(pct, 100), text=status_text)

            try:
                doc_manager.records = dict(st.session_state.records)
                updated_index, batch_result = doc_manager.add_pdfs(
                    uploaded_files=file_payload,
                    embed_model=embed_model,
                    existing_index=st.session_state.index,
                    chunk_size=cfg.chunk_size,
                    chunk_overlap=cfg.chunk_overlap,
                    progress_callback=_on_progress,
                )
                progress_bar.progress(100, text="Processing complete!")
                st.session_state.index = updated_index
                st.session_state.records = dict(doc_manager.records)
                st.session_state.storage_warning = None
                st.session_state.last_batch_result = batch_result
                st.session_state.uploader_key += 1
                st.rerun()
            except Exception as exc:
                progress_bar.empty()
                st.error(format_user_friendly_error(exc, context="PDF processing failed"))

        _render_batch_result(st.session_state.last_batch_result)

        st.divider()

        # 2. Document Management Section
        st.subheader(f"2. Uploaded PDFs ({doc_count})")
        if not records:
            st.caption("No documents in the knowledge base yet.")
        else:
            sorted_records = sorted(
                records.values(),
                key=lambda r: r.filename.lower(),
            )
            for record in sorted_records:
                col_info, col_del = st.columns([4, 1])
                with col_info:
                    size_str = format_file_size(record.file_size) if record.file_size else "—"
                    st.markdown(f"**📄 {record.filename}**")
                    st.caption(
                        f"{record.page_count} page(s) · {record.chunk_count} chunk(s) · {size_str}"
                    )
                with col_del:
                    if st.button(
                        "🗑️",
                        key=f"remove_{record.doc_hash}",
                        help=f"Remove {record.filename} from index",
                    ):
                        try:
                            doc_manager.records = dict(st.session_state.records)
                            new_index, removed = doc_manager.remove_document(
                                record.doc_hash,
                                st.session_state.index,
                            )
                            st.session_state.index = new_index
                            st.session_state.records = dict(doc_manager.records)
                            st.session_state.last_batch_result = None
                            if removed:
                                st.toast(f"Removed '{removed.filename}' from knowledge base.")
                            st.rerun()
                        except Exception as exc:
                            st.error(format_user_friendly_error(exc, context="Remove failed"))

            col_rebuild, col_clear = st.columns(2)
            with col_rebuild:
                if st.button(
                    "🔄 Rebuild",
                    use_container_width=True,
                    help="Rebuild vector index from stored PDFs",
                ):
                    try:
                        with st.spinner("Rebuilding vector index..."):
                            doc_manager.records = dict(st.session_state.records)
                            rebuilt_index, count = doc_manager.rebuild_index(
                                embed_model=embed_model,
                                chunk_size=cfg.chunk_size,
                                chunk_overlap=cfg.chunk_overlap,
                            )
                            st.session_state.index = rebuilt_index
                            st.session_state.records = dict(doc_manager.records)
                            st.session_state.storage_warning = None
                            st.session_state.last_batch_result = None
                        st.success(f"Rebuilt index ({count} document(s)).")
                        st.rerun()
                    except Exception as exc:
                        st.error(format_user_friendly_error(exc, context="Rebuild failed"))

            with col_clear:
                if st.button(
                    "🧹 Clear All",
                    use_container_width=True,
                    help="Delete all indexed PDFs and reset storage",
                ):
                    try:
                        doc_manager.clear_all()
                        st.session_state.index = None
                        st.session_state.records = {}
                        st.session_state.messages = []
                        st.session_state.storage_warning = None
                        st.session_state.last_batch_result = None
                        st.rerun()
                    except Exception as exc:
                        st.error(format_user_friendly_error(exc, context="Clear failed"))

        st.divider()

        # 3. Retrieval Settings
        with st.expander("⚙️ Retrieval Settings", expanded=False):
            st.session_state.similarity_top_k = st.slider(
                "Top-K retrieved chunks",
                min_value=2,
                max_value=8,
                value=st.session_state.similarity_top_k,
                help="Number of top matching chunks passed to Gemini for answering and citations.",
            )
            st.caption(
                f"Chunk size: {cfg.chunk_size} · Overlap: {cfg.chunk_overlap}\n"
                f"LLM: `{cfg.llm_model}` · Embeddings: `{cfg.embedding_model}`"
            )

        st.caption(
            "💾 Local vector storage saves embeddings in `storage/` across restarts. "
            "On Streamlit Cloud, local storage resets when the container restarts."
        )


# ==========================================
# MAIN CHAT WORKSPACE
# ==========================================


def _submit_question(
    question_text: str,
    cfg: AppConfig,
    llm: Any,
) -> None:
    """Process a user question, display grounded citations, and update chat history."""
    prior_history = list(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": question_text})
    with st.chat_message("user"):
        st.markdown(question_text)

    with st.chat_message("assistant"):
        with st.spinner("Searching PDFs and generating grounded answer..."):
            try:
                rag_response = answer_question(
                    index=st.session_state.index,
                    llm=llm,
                    question=question_text,
                    chat_history=prior_history,
                    similarity_top_k=st.session_state.similarity_top_k,
                    citation_chunk_size=cfg.citation_chunk_size,
                    citation_chunk_overlap=cfg.citation_chunk_overlap,
                )
                st.markdown(rag_response.answer)
                serialized_sources = _serialize_sources(rag_response)
                display_sources(serialized_sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": rag_response.answer,
                        "sources": serialized_sources,
                    }
                )
            except Exception as exc:
                friendly = format_user_friendly_error(
                    exc, context="Unable to generate answer"
                )
                st.error(friendly)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"⚠️ {friendly}",
                        "sources": [],
                        "is_error": True,
                    }
                )


def main() -> None:
    """Main Streamlit application entry point."""
    _init_session_state()
    cfg = get_config()

    # Header
    st.markdown(
        """
        <div class="app-header">
            <p class="app-title">📚 PDF AI ASSISTANT</p>
            <p class="app-subtitle">
                Your intelligent assistant for searching and understanding PDF documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load API key securely without ever displaying it
    api_key = get_google_api_key()
    if not api_key:
        st.error(
            "**GOOGLE_API_KEY is not configured.**\n\n"
            "To run locally:\n"
            "1. Copy `.env.example` to `.env`\n"
            "2. Set `GOOGLE_API_KEY=your_actual_gemini_api_key`\n"
            "3. Restart the Streamlit app.\n\n"
            "On Streamlit Community Cloud, add `GOOGLE_API_KEY` under **App Settings → Secrets**."
        )
        st.stop()

    try:
        embed_model, llm = _get_cached_models(
            api_key=api_key,
            embedding_model=cfg.embedding_model,
            llm_model=cfg.llm_model,
        )
    except Exception as exc:
        st.error(format_user_friendly_error(exc, context="Failed to initialize Gemini models"))
        st.stop()

    doc_manager = DocumentManager(config=cfg)
    _ensure_knowledge_base_loaded(doc_manager, embed_model)

    render_sidebar(cfg=cfg, doc_manager=doc_manager, embed_model=embed_model)

    # Top stats & chat controls
    doc_manager.records = dict(st.session_state.records)
    stats = doc_manager.get_summary_stats()
    col_m1, col_m2, col_m3, col_clear = st.columns([2, 2, 2, 2])
    col_m1.metric("Uploaded PDFs", stats["documents"])
    col_m2.metric("Total Pages", stats["pages"])
    col_m3.metric("Indexed Chunks", stats["chunks"])
    with col_clear:
        st.write("")
        if st.button(
            "🗑️ Clear Chat",
            use_container_width=True,
            disabled=not st.session_state.messages,
        ):
            st.session_state.messages = []
            st.rerun()

    if st.session_state.storage_warning:
        st.warning(st.session_state.storage_warning)

    st.divider()

    # Empty state when no PDFs are indexed
    if st.session_state.index is None or stats["documents"] == 0:
        st.info(
            "👈 **Get started:** Upload one or more PDF files in the sidebar and click "
            "**Process PDFs** to build your searchable knowledge base."
        )
        return

    # Suggested questions when chat is empty
    if not st.session_state.messages:
        filenames = [r.filename for r in st.session_state.records.values()]
        suggestions = build_suggested_questions(filenames)
        if suggestions:
            st.markdown("**💡 Suggested questions to get started:**")
            cols = st.columns(len(suggestions))
            for idx, suggestion in enumerate(suggestions):
                if cols[idx].button(suggestion, key=f"suggest_{idx}", use_container_width=True):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    # Render conversation history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                display_sources(message["sources"])

    # Quick follow-up chips below the latest assistant answer
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        followups = build_followup_suggestions()
        st.caption("💬 Quick follow-up questions (uses conversation history):")
        f_cols = st.columns(len(followups))
        for idx, followup in enumerate(followups):
            if f_cols[idx].button(
                followup,
                key=f"followup_{len(st.session_state.messages)}_{idx}",
                use_container_width=True,
            ):
                st.session_state.pending_question = followup
                st.rerun()

    # Handle pending question from suggestion/follow-up button or chat input
    chat_prompt = st.chat_input("Ask a question about your uploaded PDFs...")
    question_to_run = st.session_state.pending_question or chat_prompt
    if st.session_state.pending_question:
        st.session_state.pending_question = None

    if question_to_run:
        _submit_question(question_text=question_to_run, cfg=cfg, llm=llm)
        st.rerun()


if __name__ == "__main__":
    main()

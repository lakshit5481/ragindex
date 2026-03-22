# app/pages/chat.py
# ============================================================
# Chat page — main Q&A interface with persistent history,
# source citations, and document filtering
# ============================================================

import streamlit as st
from datetime import datetime

from core.vectorstore.redis_store import get_indexed_documents


def render_chat():
    st.markdown("## 💬 Ask Your Documents")

    # --- Initialize session state ---
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_doc" not in st.session_state:
        st.session_state.selected_doc = "All Documents"

    # --- Document filter ---
    _render_doc_filter()

    st.divider()

    # --- Chat history ---
    _render_chat_history()

    # --- Input ---
    _render_chat_input()


def _render_doc_filter():
    """Dropdown to restrict search to a specific document."""
    try:
        docs = get_indexed_documents()
        doc_names = ["All Documents"] + [d["filename"] for d in docs]
    except Exception:
        doc_names = ["All Documents"]

    col1, col2 = st.columns([3, 1])
    with col1:
        selected = st.selectbox(
            "🔎 Search in:",
            doc_names,
            index=0,
            help="Restrict answers to a specific document, or search across all.",
            label_visibility="collapsed",
        )
        st.session_state.selected_doc = selected

    with col2:
        if len(doc_names) > 1:
            st.caption(f"📚 {len(doc_names)-1} doc(s) indexed")
        else:
            st.caption("⚠️ No docs indexed")


def _render_chat_history():
    """Render all previous messages in the conversation."""
    if not st.session_state.messages:
        _render_welcome()
        return

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show source citations for assistant messages
            if msg["role"] == "assistant" and msg.get("sources"):
                _render_sources(msg["sources"])

            # Show timestamp
            if msg.get("timestamp"):
                st.caption(f"🕐 {msg['timestamp']}")


def _render_chat_input():
    """Handle user input and RAG pipeline execution."""
    prompt = st.chat_input(
        "Ask anything about your documents...",
        disabled=False,
    )

    if not prompt:
        return

    # Add user message
    user_msg = {
        "role": "user",
        "content": prompt,
        "timestamp": datetime.now().strftime("%H:%M"),
    }
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("🧠 Searching documents and generating answer..."):
            answer, sources, error = _run_rag(prompt)

        if error:
            st.error(f"❌ {error}")
            assistant_msg = {
                "role": "assistant",
                "content": f"❌ Error: {error}",
                "timestamp": datetime.now().strftime("%H:%M"),
            }
        else:
            st.markdown(answer)
            if sources:
                _render_sources(sources)
            st.caption(f"🕐 {datetime.now().strftime('%H:%M')}")

            assistant_msg = {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "timestamp": datetime.now().strftime("%H:%M"),
            }

    st.session_state.messages.append(assistant_msg)


def _run_rag(question: str) -> tuple[str, list, str]:
    """
    Execute the full RAG pipeline.

    Returns:
        (answer, sources, error_message)
        error_message is empty string on success
    """
    try:
        from core.retrieval.retriever import build_query_engine

        # Apply document filter if selected
        doc_filter = None
        if st.session_state.selected_doc != "All Documents":
            doc_filter = st.session_state.selected_doc

        engine = build_query_engine(filename_filter=doc_filter)
        response = engine.query(question)

        answer = str(response).strip()

        # Extract source citations
        sources = []
        seen = set()
        for node in response.source_nodes:
            filename = node.metadata.get("filename", "Unknown")
            page = node.metadata.get("page", "")
            ocr = node.metadata.get("ocr", False)
            score = round(node.score, 3) if hasattr(node, "score") and node.score else None

            key = f"{filename}_{page}"
            if key not in seen:
                seen.add(key)
                sources.append({
                    "filename": filename,
                    "page": page,
                    "ocr": ocr,
                    "score": score,
                    "preview": node.text[:150] + "..." if len(node.text) > 150 else node.text,
                })

        if not answer or answer.lower() in ["none", "empty response"]:
            return (
                "I couldn't find relevant information in your documents to answer this question. "
                "Try rephrasing, or make sure the relevant document has been uploaded and indexed.",
                [],
                "",
            )

        return answer, sources, ""

    except Exception as e:
        error_msg = str(e)

        # Friendly error messages
        if "redis" in error_msg.lower() or "connection" in error_msg.lower():
            return "", [], "Cannot connect to Redis. Check your REDIS_URL in settings."
        elif "groq" in error_msg.lower() or "api_key" in error_msg.lower():
            return "", [], "Groq API error. Check your GROQ_API_KEY in settings."
        elif "no documents" in error_msg.lower() or "empty" in error_msg.lower():
            return "", [], "No documents indexed yet. Please upload documents first."
        else:
            return "", [], f"Unexpected error: {error_msg}"


def _render_sources(sources: list):
    """Render collapsible source citations below an answer."""
    if not sources:
        return

    with st.expander(f"📚 Sources ({len(sources)} chunks retrieved)"):
        for i, src in enumerate(sources, 1):
            icon = "🔍" if not src.get("ocr") else "🔎 OCR"
            page_info = f"· Page {src['page']}" if src.get("page") else ""
            score_info = f"· Score: {src['score']}" if src.get("score") else ""

            st.markdown(
                f"**{i}. {icon} `{src['filename']}`** {page_info} {score_info}"
            )
            st.caption(src.get("preview", ""))
            if i < len(sources):
                st.divider()


def _render_welcome():
    """Welcome message shown when no chat history exists."""
    st.markdown("""
    <div style='
        text-align: center;
        padding: 3rem 1rem;
        color: #888;
    '>
        <div style='font-size: 4rem'>🔍</div>
        <h3 style='color: #ccc'>Ready to answer questions</h3>
        <p>Upload documents in the <strong>📄 Upload</strong> tab, then ask questions here.</p>
    </div>
    """, unsafe_allow_html=True)

    # Example questions
    st.markdown("#### 💡 Example questions:")
    examples = [
        "What are the main topics covered in this document?",
        "Summarize the key findings.",
        "What does the document say about [specific topic]?",
        "List all dates or deadlines mentioned.",
    ]
    cols = st.columns(2)
    for i, q in enumerate(examples):
        with cols[i % 2]:
            if st.button(q, use_container_width=True, key=f"example_{i}"):
                st.session_state.messages.append({
                    "role": "user",
                    "content": q,
                    "timestamp": datetime.now().strftime("%H:%M"),
                })
                st.rerun()

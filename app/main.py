# app/main.py - Fixed version with error handling
import sys
import os

# Fix Python path - must be before any other imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

st.set_page_config(
    page_title="RAGIndex — Document Q&A",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .stButton > button { border-radius: 8px; font-weight: 600; }
    .stProgress > div > div { background-color: #00d4aa; }
    [data-testid="stSidebar"] { background-color: #161b22; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 RAGIndex")
    st.caption("AI-powered Document Q&A")
    st.divider()

    st.markdown("#### ⚙️ Stack")
    st.info(
        "**LLM:** Groq (Llama 3.1 8B)\n\n"
        "**Embed:** bge-base-en-v1.5\n\n"
        "**Store:** Redis Cloud\n\n"
        "**Top-K:** 5 chunks"
    )

    st.divider()

    st.markdown("#### 📚 Indexed Documents")
    try:
        from core.vectorstore.redis_store import get_indexed_documents
        docs = get_indexed_documents()
        if docs:
            for doc in docs:
                icon = {"pdf": "📄", "docx": "📝", "txt": "📃"}.get(doc.get("file_type", ""), "📎")
                st.markdown(f"{icon} `{doc['filename']}`")
        else:
            st.caption("No documents indexed yet.")
    except Exception as e:
        st.caption(f"⚠️ Redis not connected:\n{str(e)[:80]}")

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Header ───────────────────────────────────────────────────
st.markdown("# 🔍 RAGIndex")
st.caption("AI-powered Document Q&A · Groq (Llama 3.1) · Redis Cloud · HuggingFace")
st.divider()

# ── Tabs ─────────────────────────────────────────────────────
tab_chat, tab_upload = st.tabs(["💬 Chat", "📄 Upload Documents"])

# ══════════════════════════════════════════════════════════════
# UPLOAD TAB
# ══════════════════════════════════════════════════════════════
with tab_upload:
    st.markdown("## 📄 Upload Documents")
    st.markdown("Upload PDF, DOCX, or TXT files to index them for Q&A.")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if not uploaded_files:
        st.markdown("""
        <div style='border:2px dashed #444;border-radius:12px;padding:3rem;text-align:center;color:#888;margin-top:1rem'>
            <div style='font-size:3rem'>📂</div>
            <h3 style='color:#ccc'>No files selected</h3>
            <p>Drag and drop files above, or click Browse files</p>
            <p style='font-size:0.85rem'>Supports: PDF · DOCX · TXT</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
        for f in uploaded_files:
            size_kb = f.size / 1024
            icon = {"pdf": "📄", "docx": "📝", "txt": "📃"}.get(f.name.split(".")[-1], "📎")
            st.markdown(f"- {icon} `{f.name}` ({size_kb:.1f} KB)")

        st.divider()
        start = st.button("🚀 Index Documents", type="primary")

        if start:
            for file in uploaded_files:
                st.markdown(f"---\n**Processing: `{file.name}`**")
                progress = st.progress(0)
                status = st.empty()

                try:
                    # Save file
                    progress.progress(10, text="💾 Saving...")
                    upload_path = os.path.join("data", "uploads")
                    os.makedirs(upload_path, exist_ok=True)
                    save_path = os.path.join(upload_path, file.name)
                    with open(save_path, "wb") as f_out:
                        f_out.write(file.read())

                    # Load
                    progress.progress(25, text="📖 Loading document...")
                    from core.ingestion.loader import load_document
                    docs = load_document(save_path)
                    status.caption(f"✅ Loaded: {len(docs)} page(s)")

                    # Chunk
                    progress.progress(45, text="✂️ Chunking...")
                    from core.ingestion.chunker import chunk_documents
                    nodes = chunk_documents(docs)
                    status.caption(f"✅ Chunked: {len(nodes)} segments")

                    # Deduplicate
                    progress.progress(60, text="🔍 Deduplicating...")
                    from core.ingestion.deduplicator import deduplicate_nodes
                    nodes = deduplicate_nodes(nodes)

                    # Tag metadata
                    progress.progress(70, text="🏷️ Tagging metadata...")
                    from core.ingestion.metadata import tag_metadata
                    nodes = tag_metadata(nodes, save_path)

                    # Index
                    progress.progress(80, text="🧠 Indexing in Redis Cloud...")
                    from core.vectorstore.redis_store import build_index
                    build_index(nodes)

                    progress.progress(100, text="✅ Done!")
                    status.success(f"✅ `{file.name}` indexed — {len(nodes)} chunks stored")

                except Exception as e:
                    progress.progress(100)
                    status.error(f"❌ Error: {str(e)}")
                    st.exception(e)  # Shows full traceback for debugging

# ══════════════════════════════════════════════════════════════
# CHAT TAB
# ══════════════════════════════════════════════════════════════
with tab_chat:
    st.markdown("## 💬 Ask Your Documents")

    # Init session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Document filter
    try:
        from core.vectorstore.redis_store import get_indexed_documents
        docs = get_indexed_documents()
        doc_names = ["All Documents"] + [d["filename"] for d in docs]
    except Exception:
        doc_names = ["All Documents"]

    selected_doc = st.selectbox(
        "🔎 Search in:",
        doc_names,
        index=0,
        label_visibility="collapsed",
    )

    st.divider()

    # Chat history
    if not st.session_state.messages:
        st.markdown("""
        <div style='text-align:center;padding:3rem 1rem;color:#888'>
            <div style='font-size:4rem'>🔍</div>
            <h3 style='color:#ccc'>Ready to answer questions</h3>
            <p>Upload documents in the <strong>📄 Upload</strong> tab first, then ask questions here.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"📚 Sources ({len(msg['sources'])} chunks)"):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(f"**{i}. `{src['filename']}`** · Page {src.get('page','?')}")
                            st.caption(src.get("preview", ""))

    # Chat input
    prompt = st.chat_input("Ask anything about your documents...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("🧠 Thinking..."):
                try:
                    from core.retrieval.retriever import build_query_engine
                    from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters

                    doc_filter = None if selected_doc == "All Documents" else selected_doc
                    engine = build_query_engine(filename_filter=doc_filter)
                    response = engine.query(prompt)
                    answer = str(response).strip()

                    # Extract sources
                    sources = []
                    seen = set()
                    for node in response.source_nodes:
                        fname = node.metadata.get("filename", "Unknown")
                        page = node.metadata.get("page", "")
                        key = f"{fname}_{page}"
                        if key not in seen:
                            seen.add(key)
                            sources.append({
                                "filename": fname,
                                "page": page,
                                "preview": node.text[:150] + "..." if len(node.text) > 150 else node.text,
                            })

                    st.markdown(answer)
                    if sources:
                        with st.expander(f"📚 Sources ({len(sources)} chunks)"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**{i}. `{src['filename']}`** · Page {src.get('page','?')}")
                                st.caption(src.get("preview", ""))

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                except Exception as e:
                    err = str(e)
                    if "groq" in err.lower() or "api_key" in err.lower():
                        msg = "❌ Groq API error — check your GROQ_API_KEY in .env"
                    elif "redis" in err.lower() or "connection" in err.lower():
                        msg = "❌ Redis connection error — check your REDIS_URL in .env"
                    elif "no documents" in err.lower():
                        msg = "❌ No documents indexed yet — upload a document first"
                    else:
                        msg = f"❌ Error: {err}"

                    st.error(msg)
                    st.exception(e)
                    st.session_state.messages.append({"role": "assistant", "content": msg})
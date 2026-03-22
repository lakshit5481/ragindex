# app/pages/upload.py
# ============================================================
# Upload page — document ingestion pipeline UI
# Handles PDF, DOCX, TXT with progress tracking
# ============================================================

import streamlit as st
from pathlib import Path
import time

from core.config import settings


def render_upload():
    st.markdown("## 📄 Upload Documents")
    st.markdown("Upload PDF, DOCX, or TXT files to index them for Q&A.")

    # --- File Upload ---
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Scanned PDFs are automatically handled with OCR (Tesseract)",
        label_visibility="collapsed",
    )

    if not uploaded_files:
        _render_empty_state()
        return

    # Show selected files
    st.markdown(f"**{len(uploaded_files)} file(s) selected:**")
    for f in uploaded_files:
        size_kb = f.size / 1024
        icon = {"pdf": "📄", "docx": "📝", "txt": "📃"}.get(f.name.split(".")[-1], "📎")
        st.markdown(f"- {icon} `{f.name}` ({size_kb:.1f} KB)")

    st.divider()

    # --- Index Button ---
    col1, col2 = st.columns([1, 3])
    with col1:
        start = st.button("🚀 Index Documents", type="primary", use_container_width=True)
    with col2:
        st.caption("This may take 30–120 seconds depending on file size and number of pages.")

    if not start:
        return

    # --- Ingestion Pipeline ---
    results = []

    for file in uploaded_files:
        st.markdown(f"---\n**Processing: `{file.name}`**")
        progress = st.progress(0, text="Starting...")
        status = st.empty()

        try:
            # Step 1: Save file
            progress.progress(10, text="💾 Saving file...")
            upload_path = Path(settings.upload_dir)
            upload_path.mkdir(parents=True, exist_ok=True)
            save_path = upload_path / file.name
            save_path.write_bytes(file.read())
            status.caption(f"✅ Saved to {save_path}")

            # Step 2: Load document
            progress.progress(25, text="📖 Loading document...")
            from core.ingestion.loader import load_document
            docs = load_document(str(save_path))
            status.caption(f"✅ Loaded: {len(docs)} page(s)")

            # Step 3: Chunk
            progress.progress(45, text="✂️ Semantic chunking...")
            from core.ingestion.chunker import chunk_documents
            nodes = chunk_documents(docs)
            status.caption(f"✅ Chunked: {len(nodes)} segments")

            # Step 4: Deduplicate
            progress.progress(60, text="🔍 Deduplicating...")
            from core.ingestion.deduplicator import deduplicate_nodes
            nodes = deduplicate_nodes(nodes)
            status.caption(f"✅ After dedup: {len(nodes)} unique segments")

            # Step 5: Tag metadata
            progress.progress(70, text="🏷️ Tagging metadata...")
            from core.ingestion.metadata import tag_metadata
            nodes = tag_metadata(nodes, str(save_path))
            status.caption(f"✅ Metadata tagged")

            # Step 6: Embed + index in Redis
            progress.progress(80, text="🧠 Embedding & indexing in Redis Cloud...")
            from core.vectorstore.redis_store import build_index
            build_index(nodes)
            progress.progress(100, text="✅ Done!")

            status.success(f"✅ `{file.name}` indexed successfully — {len(nodes)} chunks stored in Redis")
            results.append({"file": file.name, "chunks": len(nodes), "success": True})

        except Exception as e:
            progress.progress(100, text="❌ Failed")
            status.error(f"❌ Failed to index `{file.name}`: {str(e)}")
            results.append({"file": file.name, "error": str(e), "success": False})

    # --- Summary ---
    st.divider()
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    if successful:
        total_chunks = sum(r["chunks"] for r in successful)
        st.success(
            f"🎉 **Indexing complete!** "
            f"{len(successful)} file(s) indexed, {total_chunks} total chunks stored.\n\n"
            f"Switch to the **💬 Chat** tab to start asking questions."
        )

    if failed:
        st.error(f"⚠️ {len(failed)} file(s) failed to index. Check errors above.")


def _render_empty_state():
    st.markdown("""
    <div style='
        border: 2px dashed #444;
        border-radius: 12px;
        padding: 3rem;
        text-align: center;
        color: #888;
        margin-top: 1rem;
    '>
        <div style='font-size: 3rem'>📂</div>
        <h3 style='color:#ccc'>No files selected</h3>
        <p>Drag and drop files above, or click Browse files</p>
        <p style='font-size:0.85rem'>Supports: PDF · DOCX · TXT<br>Scanned PDFs handled with OCR automatically</p>
    </div>
    """, unsafe_allow_html=True)

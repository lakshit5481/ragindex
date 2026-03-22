# app/components/sidebar.py
# ============================================================
# Sidebar — shows indexed documents, model info, session controls
# ============================================================

import streamlit as st
from core.vectorstore.redis_store import get_indexed_documents
from core.llm.groq_client import get_available_models
from core.config import settings


def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 1rem 0'>
            <h2 style='margin:0; font-size:1.5rem'>🔍 RAGIndex</h2>
            <p style='color: #888; font-size:0.8rem; margin:0'>Offline-first Document Q&A</p>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # --- Model Info ---
        st.markdown("#### ⚙️ Configuration")
        st.info(
            f"**LLM:** {settings.llm_model}\n\n"
            f"**Embed:** bge-base-en-v1.5\n\n"
            f"**Store:** Redis Cloud\n\n"
            f"**Top-K:** {settings.top_k} chunks"
        )

        # --- Model Selector ---
        with st.expander("🔧 Change Model"):
            selected = st.selectbox(
                "Groq Model",
                get_available_models(),
                index=0,
                help="Larger models = better quality but slower"
            )
            if selected != settings.llm_model:
                st.caption(f"ℹ️ Restart app to apply model change or set LLM_MODEL={selected} in .env")

        st.divider()

        # --- Indexed Documents ---
        st.markdown("#### 📚 Indexed Documents")

        try:
            docs = get_indexed_documents()
            if docs:
                for doc in docs:
                    icon = {"pdf": "📄", "docx": "📝", "txt": "📃"}.get(doc["file_type"], "📎")
                    st.markdown(f"{icon} `{doc['filename']}`")
                    if doc.get("indexed_at"):
                        st.caption(f"   Indexed: {doc['indexed_at'][:10]}")
            else:
                st.caption("No documents indexed yet.\nUpload documents in the Upload tab.")
        except Exception:
            st.caption("⚠️ Could not connect to Redis.\nCheck your REDIS_URL in settings.")

        st.divider()

        # --- Session Controls ---
        st.markdown("#### 🗂️ Session")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # --- Links ---
        st.divider()
        st.markdown("""
        <div style='font-size:0.75rem; color:#888'>
            <a href='https://console.groq.com' target='_blank'>Groq Console</a> ·
            <a href='https://redis.io/try-free' target='_blank'>Redis Cloud</a> ·
            <a href='https://huggingface.co' target='_blank'>HuggingFace</a>
        </div>
        """, unsafe_allow_html=True)

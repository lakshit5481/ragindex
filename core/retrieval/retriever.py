# core/retrieval/retriever.py
# ============================================================
# Query engine — ties together retrieval + LLM generation
# This is the heart of the RAG pipeline
# ============================================================

from loguru import logger

from core.config import settings


def build_query_engine(filename_filter: str = None):
    """
    Build a RAG query engine for answering questions.

    Full pipeline:
        User Question
            → Embed question (HuggingFace API)
            → Find top-K similar chunks (Redis vector search)
            → Build context prompt
            → Generate answer (Groq / Llama 3.1)
            → Return answer + source citations

    Args:
        filename_filter: Optional — restrict search to specific document.
                        e.g., "report.pdf" only searches that file.

    Returns:
        RetrieverQueryEngine ready to call .query(question)
    """
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.core.response_synthesizers import get_response_synthesizer
    from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters

    from core.vectorstore.redis_store import load_index
    from core.llm.groq_client import get_llm

    logger.info(f"Building query engine (top_k={settings.top_k}, filter={filename_filter})")

    # Load index from Redis
    index = load_index()

    # Optional metadata filter — restrict to specific document
    filters = None
    if filename_filter:
        filters = MetadataFilters(filters=[
            MetadataFilter(key="filename", value=filename_filter)
        ])

    # Retriever: embeds question → finds similar chunks in Redis
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=settings.top_k,
        filters=filters,
    )

    # Response synthesizer: takes retrieved chunks + question → LLM answer
    # "compact" mode = fits all chunks in one prompt (efficient for small top_k)
    synthesizer = get_response_synthesizer(
        llm=get_llm(),
        response_mode="compact",
        streaming=False,           # Set True for streaming UI updates
        verbose=False,
    )

    engine = RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
    )

    logger.info("Query engine ready")
    return engine


def build_streaming_engine(filename_filter: str = None):
    """
    Same as build_query_engine but with streaming enabled.
    Use this for real-time token streaming in the Streamlit UI.
    """
    from llama_index.core.query_engine import RetrieverQueryEngine
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.core.response_synthesizers import get_response_synthesizer
    from llama_index.core.vector_stores.types import MetadataFilter, MetadataFilters

    from core.vectorstore.redis_store import load_index
    from core.llm.groq_client import get_llm

    index = load_index()

    filters = None
    if filename_filter:
        filters = MetadataFilters(filters=[
            MetadataFilter(key="filename", value=filename_filter)
        ])

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=settings.top_k,
        filters=filters,
    )

    synthesizer = get_response_synthesizer(
        llm=get_llm(),
        response_mode="compact",
        streaming=True,
    )

    return RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=synthesizer,
    )

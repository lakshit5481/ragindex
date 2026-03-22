# core/ingestion/chunker.py
# ============================================================
# Semantic chunking — splits documents at meaning boundaries
# instead of fixed token counts, preserving context integrity
# ============================================================

from loguru import logger
from core.config import settings


def chunk_documents(documents: list) -> list:
    """
    Split documents into semantically coherent chunks (nodes).

    How it works:
        1. Embeds each sentence using the embedding model
        2. Measures cosine similarity between adjacent sentences
        3. Creates a new chunk when similarity drops sharply
           (topic change detected at 95th percentile threshold)

    Why semantic over fixed-size:
        Fixed: "...end of topic A. [SPLIT] Start of topic B..."  ← breaks context
        Semantic: keeps related sentences together, splits at natural boundaries

    Args:
        documents: List of LlamaIndex Document objects

    Returns:
        List of LlamaIndex Node objects (chunks ready for embedding)
    """
    from llama_index.core.node_parser import SemanticSplitterNodeParser
    from llama_index.core.node_parser import SentenceSplitter
    from core.embeddings.embedder import get_embed_model

    logger.info(f"Chunking {len(documents)} documents semantically...")

    try:
        embed_model = get_embed_model()
        splitter = SemanticSplitterNodeParser(
            buffer_size=1,                          # Compare 1 sentence at a time
            breakpoint_percentile_threshold=95,     # Only top 5% drops trigger split
            embed_model=embed_model,
        )
        nodes = splitter.get_nodes_from_documents(documents)
        logger.info(f"Semantic chunking: {len(documents)} docs → {len(nodes)} nodes")

    except Exception as e:
        # Fallback to sentence-based splitting if semantic fails
        logger.warning(f"Semantic chunking failed ({e}), falling back to sentence splitter")
        splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        nodes = splitter.get_nodes_from_documents(documents)
        logger.info(f"Sentence chunking: {len(documents)} docs → {len(nodes)} nodes")

    return nodes

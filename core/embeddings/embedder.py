# core/embeddings/embedder.py
# ============================================================
# HuggingFace Inference API embeddings — runs on HF servers,
# no local model download needed (free tier: 1000 req/day)
# Model: BAAI/bge-base-en-v1.5 — top retrieval benchmark model
# ============================================================

from functools import lru_cache
from loguru import logger

from core.config import settings


@lru_cache(maxsize=1)
def get_embed_model():
    """
    Returns HuggingFace Inference API embedding model.
    Cached so the client is only initialized once per session.

    Falls back to local model if HF token not set (for local dev).
    """
    if settings.hf_token:
        logger.info(f"Using HuggingFace Inference API: {settings.embed_model}")
        try:
            from llama_index.embeddings.huggingface import HuggingFaceInferenceAPIEmbedding
            return HuggingFaceInferenceAPIEmbedding(
                model_name=settings.embed_model,
                token=settings.hf_token,
            )
        except ImportError:
            logger.warning("HuggingFaceInferenceAPIEmbedding not available, falling back to local")

    # Fallback: local model (requires ~500MB RAM)
    logger.info(f"Using local HuggingFace embedding: {settings.embed_model}")
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(
        model_name=settings.embed_model,
        embed_batch_size=32,
    )

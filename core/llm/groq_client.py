# core/llm/groq_client.py
# ============================================================
# Groq LLM client — runs Llama 3.1 8B in the cloud
# Free tier: 14,400 requests/day, extremely fast inference
# ============================================================

from functools import lru_cache
from loguru import logger

from core.config import settings


@lru_cache(maxsize=1)
def get_llm():
    """
    Initialize Groq LLM client.

    Model options (set in .env):
        - llama-3.1-8b-instant   → fastest, good quality (recommended)
        - llama-3.3-70b-versatile → slower, higher quality
        - mixtral-8x7b-32768     → best for long documents (32k context)

    Cached with lru_cache — client initialized once per session.

    Returns:
        LlamaIndex-compatible LLM object
    """
    from llama_index.llms.groq import Groq

    if not settings.groq_api_key:
        raise ValueError(
            "GROQ_API_KEY not set. "
            "Get a free key at https://console.groq.com"
        )

    logger.info(f"Initializing Groq LLM: {settings.llm_model}")

    llm = Groq(
        model=settings.llm_model,
        api_key=settings.groq_api_key,
        request_timeout=60.0,      # Groq is fast but give buffer
        max_tokens=2048,           # Max response length
        temperature=0.1,           # Low temp = more factual, less hallucination
    )

    logger.info("Groq LLM ready")
    return llm


def get_available_models() -> list[str]:
    """Return list of available Groq model names."""
    return [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "mixtral-8x7b-32768",
        "gemma2-9b-it",
    ]

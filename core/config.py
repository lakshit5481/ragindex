# core/config.py
# ============================================================
# Central configuration — reads from .env or Streamlit secrets
# ============================================================

from pydantic_settings import BaseSettings
from functools import lru_cache
import streamlit as st
import os


class Settings(BaseSettings):
    # LLM — Groq
    groq_api_key: str = ""
    llm_model: str = "llama-3.1-8b-instant"

    # Embeddings — HuggingFace
    hf_token: str = ""
    embed_model: str = "BAAI/bge-base-en-v1.5"

    # Vector Store — Redis Cloud
    redis_url: str = "redis://localhost:6379"

    # RAG parameters
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5

    # File paths
    upload_dir: str = "data/uploads"
    processed_dir: str = "data/processed"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


def _load_from_streamlit_secrets() -> dict:
    """Load secrets from Streamlit Cloud secrets manager if available."""
    try:
        return dict(st.secrets)
    except Exception:
        return {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Load settings with priority:
    1. Streamlit Cloud secrets (production)
    2. .env file (local development)
    3. Environment variables
    """
    streamlit_secrets = _load_from_streamlit_secrets()

    # Merge streamlit secrets into environment so pydantic picks them up
    for key, value in streamlit_secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key.upper(), value)

    return Settings()


# Global settings instance
settings = get_settings()

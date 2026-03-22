# tests/test_retrieval.py
# ============================================================
# Unit tests for retrieval and LLM components
# Run: pytest tests/test_retrieval.py -v
# ============================================================

import pytest
from unittest.mock import patch, MagicMock


class TestGroqClient:
    def test_raises_without_api_key(self, monkeypatch):
        """Should raise ValueError if GROQ_API_KEY is not set."""
        monkeypatch.setenv("GROQ_API_KEY", "")

        # Clear lru_cache so it re-reads the env
        from core.llm import groq_client
        groq_client.get_llm.cache_clear()

        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            groq_client.get_llm()

    def test_available_models_returns_list(self):
        from core.llm.groq_client import get_available_models
        models = get_available_models()
        assert isinstance(models, list)
        assert len(models) >= 1
        assert "llama-3.1-8b-instant" in models


class TestEmbedder:
    def test_embedder_returns_object(self, monkeypatch):
        """Embedder should initialize without error when HF token set."""
        monkeypatch.setenv("HF_TOKEN", "hf_fake_token_for_testing")

        from core.embeddings import embedder
        embedder.get_embed_model.cache_clear()

        with patch("llama_index.embeddings.huggingface.HuggingFaceInferenceAPIEmbedding") as mock:
            mock.return_value = MagicMock()
            model = embedder.get_embed_model()
            assert model is not None


class TestQueryEngine:
    def test_build_query_engine_with_filter(self):
        """Query engine should accept filename filter without error."""
        mock_index = MagicMock()
        mock_llm = MagicMock()

        with patch("core.retrieval.retriever.load_index", return_value=mock_index), \
             patch("core.retrieval.retriever.get_llm", return_value=mock_llm):

            from core.retrieval.retriever import build_query_engine
            engine = build_query_engine(filename_filter="report.pdf")
            assert engine is not None

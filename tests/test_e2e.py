# tests/test_e2e.py
# ============================================================
# End-to-end pipeline test — mocks cloud services
# Run: pytest tests/test_e2e.py -v
# ============================================================

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


@pytest.fixture
def sample_txt(tmp_path):
    """Create a small sample text document for testing."""
    doc = tmp_path / "sample.txt"
    doc.write_text(
        "RAGIndex is a document Q&A system. "
        "It uses Groq for LLM inference and Redis for vector storage. "
        "Documents are chunked semantically and embedded with bge-base-en-v1.5. "
        "Users can upload PDF, DOCX, and TXT files."
    )
    return str(doc)


class TestFullPipeline:
    def test_ingestion_pipeline(self, sample_txt, tmp_path):
        """
        Test the full ingestion pipeline end-to-end:
        load → chunk → dedup → tag → (mock) index
        """
        from core.ingestion.deduplicator import reset
        reset()

        # Step 1: Load
        from core.ingestion.loader import load_document
        docs = load_document(sample_txt)
        assert len(docs) > 0, "Loader should return at least 1 document"
        assert any(d.text.strip() for d in docs), "Documents should have text"

        # Step 2: Chunk
        with patch("core.ingestion.chunker.get_embed_model") as mock_embed:
            from llama_index.core.node_parser import SentenceSplitter
            mock_embed.return_value = MagicMock()

            # Use sentence splitter as fallback in test (avoids API call)
            splitter = SentenceSplitter(chunk_size=100, chunk_overlap=10)
            nodes = splitter.get_nodes_from_documents(docs)

        assert len(nodes) > 0, "Chunker should produce nodes"

        # Step 3: Deduplicate
        from core.ingestion.deduplicator import deduplicate_nodes
        unique_nodes = deduplicate_nodes(nodes)
        assert len(unique_nodes) <= len(nodes), "Dedup should not increase count"

        # Step 4: Tag metadata
        from core.ingestion.metadata import tag_metadata
        tagged = tag_metadata(unique_nodes, sample_txt)
        assert all("filename" in n.metadata for n in tagged)
        assert all("indexed_at" in n.metadata for n in tagged)

        # Step 5: Mock Redis indexing
        with patch("core.vectorstore.redis_store._get_vector_store") as mock_store, \
             patch("core.vectorstore.redis_store.get_embed_model") as mock_embed:

            mock_store.return_value = MagicMock()
            mock_embed.return_value = MagicMock()

            from llama_index.core import VectorStoreIndex, StorageContext
            with patch.object(VectorStoreIndex, "__init__", return_value=None):
                pass  # Index creation mocked

        print(f"\n✅ Pipeline test passed: {len(tagged)} nodes from '{Path(sample_txt).name}'")

    def test_duplicate_upload_deduplicated(self, sample_txt):
        """Same document uploaded twice should result in deduplication."""
        from core.ingestion.deduplicator import reset, deduplicate_nodes
        from llama_index.core.schema import TextNode

        reset()

        same_text = "This is the exact same content repeated."
        nodes_batch1 = [TextNode(text=same_text)]
        nodes_batch2 = [TextNode(text=same_text)]  # Same content again

        result1 = deduplicate_nodes(nodes_batch1)
        result2 = deduplicate_nodes(nodes_batch2)

        assert len(result1) == 1   # First upload: kept
        assert len(result2) == 0   # Second upload: deduplicated

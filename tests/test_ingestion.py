# tests/test_ingestion.py
# ============================================================
# Unit tests for the ingestion pipeline
# Run: pytest tests/test_ingestion.py -v
# ============================================================

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


# ── Loader tests ────────────────────────────────────────────

class TestLoader:
    def test_unsupported_format_raises(self, tmp_path):
        """Non-PDF/DOCX/TXT files should raise ValueError."""
        from core.ingestion.loader import load_document
        fake = tmp_path / "file.xyz"
        fake.write_text("content")
        with pytest.raises(ValueError, match="Unsupported file format"):
            load_document(str(fake))

    def test_missing_file_raises(self):
        """Missing file should raise FileNotFoundError."""
        from core.ingestion.loader import load_document
        with pytest.raises(FileNotFoundError):
            load_document("/nonexistent/path/file.pdf")

    def test_txt_loads_correctly(self, tmp_path):
        """TXT files should be loaded and return Document objects."""
        from core.ingestion.loader import load_document
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("This is a test document with some content.")
        docs = load_document(str(txt_file))
        assert len(docs) > 0
        assert "test document" in docs[0].text


# ── Deduplicator tests ───────────────────────────────────────

class TestDeduplicator:
    def setup_method(self):
        """Reset dedup state before each test."""
        from core.ingestion.deduplicator import reset
        reset()

    def test_same_text_is_duplicate(self):
        from core.ingestion.deduplicator import is_duplicate
        assert is_duplicate("hello world") is False   # First time: not dup
        assert is_duplicate("hello world") is True    # Second time: dup

    def test_different_text_not_duplicate(self):
        from core.ingestion.deduplicator import is_duplicate
        assert is_duplicate("text one") is False
        assert is_duplicate("text two") is False      # Different: not dup

    def test_deduplicate_nodes_removes_dups(self):
        from core.ingestion.deduplicator import deduplicate_nodes
        from llama_index.core.schema import TextNode

        nodes = [
            TextNode(text="unique content A"),
            TextNode(text="unique content B"),
            TextNode(text="unique content A"),   # duplicate
        ]
        result = deduplicate_nodes(nodes)
        assert len(result) == 2

    def test_empty_list_returns_empty(self):
        from core.ingestion.deduplicator import deduplicate_nodes
        assert deduplicate_nodes([]) == []


# ── Metadata tests ───────────────────────────────────────────

class TestMetadata:
    def test_metadata_tagged_correctly(self):
        from core.ingestion.metadata import tag_metadata
        from llama_index.core.schema import TextNode

        nodes = [TextNode(text="some content")]
        result = tag_metadata(nodes, "/data/uploads/report.pdf")

        assert result[0].metadata["filename"] == "report.pdf"
        assert result[0].metadata["file_type"] == "pdf"
        assert result[0].metadata["file_path"] == "/data/uploads/report.pdf"
        assert "indexed_at" in result[0].metadata
        assert result[0].metadata["char_count"] == len("some content")

    def test_all_nodes_tagged(self):
        from core.ingestion.metadata import tag_metadata
        from llama_index.core.schema import TextNode

        nodes = [TextNode(text=f"content {i}") for i in range(5)]
        result = tag_metadata(nodes, "/data/test.txt")
        assert all("filename" in n.metadata for n in result)


# ── OCR tests ────────────────────────────────────────────────

class TestOCR:
    def test_ocr_returns_empty_for_invalid_pdf(self, tmp_path):
        """Invalid PDF should return empty list gracefully."""
        from core.ingestion.ocr import ocr_fallback
        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_bytes(b"not a real pdf")
        result = ocr_fallback(str(fake_pdf))
        assert isinstance(result, list)

# core/ingestion/loader.py
# ============================================================
# Document loader supporting PDF, DOCX, and TXT
# Automatically falls back to OCR for scanned/image PDFs
# ============================================================

from pathlib import Path
from loguru import logger


SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}


def load_document(file_path: str) -> list:
    """
    Load a document and extract text content.

    For PDFs:
        1. Try standard text extraction (pypdf via LlamaIndex)
        2. If no text found → OCR fallback (Tesseract)

    For DOCX/TXT:
        Standard extraction via LlamaIndex SimpleDirectoryReader

    Args:
        file_path: Absolute or relative path to document

    Returns:
        List of LlamaIndex Document objects
    """
    from llama_index.core import SimpleDirectoryReader

    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: '{suffix}'. "
            f"Supported: {', '.join(SUPPORTED_FORMATS)}"
        )

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info(f"Loading document: {path.name} ({suffix})")

    if suffix == ".pdf":
        return _load_pdf(file_path)
    else:
        return _load_standard(file_path)


def _load_pdf(file_path: str) -> list:
    """Load PDF with OCR fallback for scanned documents."""
    from llama_index.core import SimpleDirectoryReader
    from core.ingestion.ocr import ocr_fallback

    # Attempt standard text extraction
    docs = SimpleDirectoryReader(input_files=[file_path]).load_data()

    # Check if meaningful text was extracted
    total_text = " ".join(d.text for d in docs).strip()

    if not total_text or len(total_text) < 50:
        logger.warning(
            f"No text extracted from PDF (likely scanned). "
            f"Falling back to OCR: {file_path}"
        )
        docs = ocr_fallback(file_path)
    else:
        logger.info(f"PDF text extracted: {len(total_text)} chars from {len(docs)} pages")

    return docs


def _load_standard(file_path: str) -> list:
    """Load DOCX or TXT files using LlamaIndex."""
    from llama_index.core import SimpleDirectoryReader

    docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
    total_text = " ".join(d.text for d in docs).strip()
    logger.info(f"Document loaded: {len(total_text)} chars, {len(docs)} sections")
    return docs

# core/ingestion/ocr.py
# ============================================================
# Tesseract OCR fallback for scanned/image-based PDFs
# Triggered only when standard PDF text extraction returns empty
# ============================================================

from loguru import logger
from llama_index.core import Document


def ocr_fallback(pdf_path: str) -> list:
    """
    Convert scanned PDF pages to text using Tesseract OCR.

    Pipeline:
        PDF → PIL Images (via pdf2image/poppler) → Text (via pytesseract)

    Args:
        pdf_path: Path to the scanned PDF file

    Returns:
        List of LlamaIndex Document objects, one per page
    """
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        logger.error("OCR dependencies missing. Run: pip install pytesseract pdf2image")
        return []

    logger.info(f"Running OCR on: {pdf_path}")
    docs = []

    try:
        # Render each PDF page as a 300 DPI image for better OCR accuracy
        images = convert_from_path(pdf_path, dpi=300)

        for i, img in enumerate(images):
            # Tesseract reads the image and returns extracted text
            text = pytesseract.image_to_string(img, lang="eng")

            if text.strip():
                docs.append(Document(
                    text=text,
                    metadata={
                        "source": pdf_path,
                        "page": i + 1,
                        "ocr": True,          # Flag: answer came from OCR
                        "total_pages": len(images),
                    }
                ))
                logger.debug(f"OCR page {i+1}: extracted {len(text)} chars")
            else:
                logger.warning(f"OCR page {i+1}: no text found")

    except Exception as e:
        logger.error(f"OCR failed for {pdf_path}: {e}")

    logger.info(f"OCR complete: {len(docs)} pages extracted from {pdf_path}")
    return docs

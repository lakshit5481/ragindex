# core/ingestion/metadata.py
# ============================================================
# Metadata tagging for nodes — enables source citations
# and metadata-based filtering at query time
# ============================================================

from pathlib import Path
from datetime import datetime
from loguru import logger


def tag_metadata(nodes: list, file_path: str) -> list:
    """
    Attach rich metadata to each node (chunk).

    Metadata stored per node:
        - filename:      "report.pdf"
        - file_path:     "/data/uploads/report.pdf"
        - file_type:     "pdf"
        - indexed_at:    "2024-01-15T10:30:00"
        - char_count:    number of characters in chunk

    This metadata is stored alongside vectors in Redis and
    returned with every retrieval result — enables:
        1. Source citations: "Answer from report.pdf, page 3"
        2. Filtered search: "only search in this specific doc"
        3. Debugging: trace exactly which chunk was used

    Args:
        nodes:     List of LlamaIndex Node objects
        file_path: Path to the source document

    Returns:
        Same nodes with metadata updated
    """
    path = Path(file_path)
    filename = path.name
    file_type = path.suffix.lower().lstrip(".")
    indexed_at = datetime.utcnow().isoformat()

    for node in nodes:
        node.metadata.update({
            "filename": filename,
            "file_path": str(file_path),
            "file_type": file_type,
            "indexed_at": indexed_at,
            "char_count": len(node.text),
        })

    logger.info(f"Metadata tagged: {len(nodes)} nodes from '{filename}'")
    return nodes

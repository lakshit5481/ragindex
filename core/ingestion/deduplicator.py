# core/ingestion/deduplicator.py
# ============================================================
# Hash-based deduplication to prevent duplicate chunks
# in the vector store — improves retrieval quality
# ============================================================

import hashlib
from loguru import logger


# In-memory set of seen content hashes (per session)
_seen_hashes: set = set()


def reset():
    """Clear deduplication state — call between indexing sessions if needed."""
    global _seen_hashes
    _seen_hashes = set()


def _hash_text(text: str) -> str:
    """
    Generate MD5 fingerprint of text content.
    Same text → always same 32-char hex string.
    """
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


def is_duplicate(text: str) -> bool:
    """
    Check if text has been seen before.
    Adds to seen set if not duplicate.

    Returns:
        True if duplicate (should be skipped)
        False if new (should be indexed)
    """
    h = _hash_text(text)
    if h in _seen_hashes:
        return True
    _seen_hashes.add(h)
    return False


def deduplicate_nodes(nodes: list) -> list:
    """
    Filter out duplicate nodes from a list.

    Common duplicates:
        - Same document uploaded twice
        - Repeated headers/footers across PDF pages
        - Boilerplate legal text in every section

    Args:
        nodes: List of LlamaIndex Node objects

    Returns:
        Deduplicated list of nodes
    """
    original_count = len(nodes)
    unique_nodes = [node for node in nodes if not is_duplicate(node.text)]
    removed = original_count - len(unique_nodes)

    if removed > 0:
        logger.info(f"Deduplication: removed {removed} duplicate chunks, kept {len(unique_nodes)}")
    else:
        logger.info(f"Deduplication: no duplicates found in {original_count} chunks")

    return unique_nodes

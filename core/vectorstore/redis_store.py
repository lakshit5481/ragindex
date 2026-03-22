# core/vectorstore/redis_store.py
# ============================================================
# Fixed for new RedisVectorStore API — requires IndexSchema
# ============================================================

from loguru import logger
from core.config import settings

INDEX_NAME = "ragindex_docs"


def _get_schema():
    """
    Build IndexSchema for RedisVectorStore.
    Defines vector dimensions and metadata fields to store.
    """
    from redisvl.schema import IndexSchema

    schema = IndexSchema.from_dict({
        "index": {
            "name": INDEX_NAME,
            "prefix": "doc",
            "storage_type": "hash",
        },
        "fields": [
            {
                "name": "id",
                "type": "tag",
            },
            {
                "name": "doc_id",
                "type": "tag",
            },
            {
                "name": "text",
                "type": "text",
            },
            {
                "name": "filename",
                "type": "tag",
            },
            {
                "name": "file_type",
                "type": "tag",
            },
            {
                "name": "indexed_at",
                "type": "text",
            },
            {
                "name": "vector",
                "type": "vector",
                "attrs": {
                    "dims": 768,              # bge-base-en-v1.5 output size
                    "algorithm": "flat",
                    "distance_metric": "cosine",
                },
            },
        ],
    })
    return schema


def _get_vector_store():
    """Create RedisVectorStore using new IndexSchema API."""
    from llama_index.vector_stores.redis import RedisVectorStore

    schema = _get_schema()
    return RedisVectorStore(
        schema=schema,
        redis_url=settings.redis_url,
    )


def build_index(nodes: list):
    """
    Embed nodes and store in Redis Cloud.

    Args:
        nodes: Metadata-tagged, deduplicated Node objects

    Returns:
        VectorStoreIndex
    """
    from llama_index.core import VectorStoreIndex, StorageContext
    from core.embeddings.embedder import get_embed_model

    logger.info(f"Building index: embedding {len(nodes)} nodes → Redis Cloud")

    vector_store = _get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=get_embed_model(),
        show_progress=True,
    )

    logger.info(f"✅ Index built: {len(nodes)} vectors stored in Redis Cloud")
    return index


def load_index():
    """
    Load existing index from Redis Cloud for querying.

    Returns:
        VectorStoreIndex backed by Redis data
    """
    from llama_index.core import VectorStoreIndex, StorageContext
    from core.embeddings.embedder import get_embed_model

    logger.info("Loading index from Redis Cloud...")

    vector_store = _get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
        embed_model=get_embed_model(),
    )

    logger.info("✅ Index loaded from Redis Cloud")
    return index


def get_indexed_documents() -> list:
    """
    Get list of all documents currently indexed in Redis.
    Used by the UI sidebar to show what's been indexed.
    """
    try:
        import redis as redis_lib
        r = redis_lib.from_url(settings.redis_url)
        keys = r.keys("doc:*")

        docs_seen = set()
        docs = []

        for key in keys:
            try:
                data = r.hgetall(key)
                filename = data.get(b"filename", b"").decode("utf-8")
                if filename and filename not in docs_seen:
                    docs_seen.add(filename)
                    docs.append({
                        "filename": filename,
                        "file_type": data.get(b"file_type", b"").decode("utf-8"),
                        "indexed_at": data.get(b"indexed_at", b"").decode("utf-8"),
                    })
            except Exception:
                continue

        return sorted(docs, key=lambda x: x.get("indexed_at", ""), reverse=True)

    except Exception as e:
        logger.warning(f"Could not fetch indexed documents: {e}")
        return []
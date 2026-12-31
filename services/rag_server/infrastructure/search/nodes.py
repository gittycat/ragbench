"""Conversion of document_chunks rows to LlamaIndex nodes."""

from typing import Any

from llama_index.core.schema import TextNode

# LlamaIndex renders node metadata into LLM prompts and reranker input. Only the
# file name is useful there. In particular `source_locator` repeats the chunk text.
PROMPT_METADATA_KEYS = frozenset({"file_name"})


def row_to_node(row: Any) -> TextNode:
    """Build a node from a chunk row. Both retrievers must use this: fusion dedupes on node id."""
    metadata = dict(row.metadata) if row.metadata else {}
    source_locator = getattr(row, "source_locator", None)
    metadata.update({
        "document_id": str(row.document_id),
        "chunk_index": row.chunk_index,
        "file_name": row.file_name,
        "file_type": row.file_type,
        "path": row.file_path,
        "file_size_bytes": row.file_size_bytes,
        "file_hash": row.file_hash,
        "uploaded_at": row.uploaded_at.isoformat() if row.uploaded_at else None,
        "source_locator": dict(source_locator) if source_locator else None,
    })
    hidden_keys = [key for key in metadata if key not in PROMPT_METADATA_KEYS]
    return TextNode(
        id_=f"{row.document_id}-chunk-{row.chunk_index}",
        text=row.content,
        metadata=metadata,
        excluded_llm_metadata_keys=hidden_keys,
        excluded_embed_metadata_keys=hidden_keys,
    )

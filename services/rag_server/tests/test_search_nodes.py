"""Chunk rows become nodes whose prompt text carries no internal metadata."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from llama_index.core.schema import MetadataMode, NodeWithScore

from infrastructure.config.models_config import PiiConfig
from infrastructure.pii.postprocessor import PIIMaskingPostprocessor
from infrastructure.pii.service import TokenMapping, reset_pii_service
from infrastructure.search.nodes import row_to_node

CHUNK = "The severance terms were agreed with John Smith."


def _row():
    return SimpleNamespace(
        document_id=uuid4(),
        chunk_index=3,
        content=CHUNK,
        metadata={"schema_name": "docling"},
        source_locator={"normalized_text": CHUNK, "document_hash": "a" * 64},
        file_name="terms.pdf",
        file_type=".pdf",
        file_path="/app/documents/terms.pdf",
        file_size_bytes=10,
        file_hash="a" * 64,
        uploaded_at=datetime(2026, 1, 1),
    )


@pytest.mark.parametrize("mode", [MetadataMode.LLM, MetadataMode.EMBED])
def test_prompt_contains_the_chunk_once_and_only_the_file_name(mode):
    rendered = row_to_node(_row()).get_content(metadata_mode=mode)
    assert rendered.count(CHUNK) == 1
    assert "file_name: terms.pdf" in rendered
    assert "a" * 64 not in rendered
    assert "/app/documents" not in rendered


def test_metadata_stays_available_to_code():
    row = _row()
    node = row_to_node(row)
    assert node.node_id == f"{row.document_id}-chunk-3"
    assert node.metadata["source_locator"]["normalized_text"] == CHUNK


def test_masking_does_not_leak_the_original_text_through_the_locator():
    config = PiiConfig(enabled=True)
    reset_pii_service()
    with patch("infrastructure.pii.config.get_pii_config", return_value=config), patch(
        "infrastructure.pii.service.get_pii_config", return_value=config
    ):
        node = row_to_node(_row())
        masked = PIIMaskingPostprocessor(token_mapping=TokenMapping()).postprocess_nodes(
            [NodeWithScore(node=node, score=1.0)]
        )[0].node
    reset_pii_service()

    assert "John Smith" not in masked.get_content(metadata_mode=MetadataMode.LLM)
    assert masked.node_id == node.node_id


def test_only_the_file_name_is_embedded_with_the_chunk_text():
    from llama_index.core.schema import MetadataMode, TextNode
    from pipelines.ingestion import add_document_metadata_to_chunks

    node = TextNode(text="Hull and armour.", metadata={"file_hash": "abc123"})
    add_document_metadata_to_chunks([node], "doc-1", {"file_name": "ship.pdf", "path": "/tmp"})

    assert node.get_content(metadata_mode=MetadataMode.EMBED) == "file_name: ship.pdf\n\nHull and armour."
    assert node.metadata["file_hash"] == "abc123"

import pytest
from langchain_core.documents import Document

from src.controllers.ProcessesController import ProcessController
from src.models.enums import ChunkingStrategyEnum
from src.routers.schemes.data import ProcessRequest


def _controller(embedding_client=None):
    controller = ProcessController.__new__(ProcessController)
    controller.embedding_client = embedding_client
    return controller


def test_fixed_size_strategy_splits_by_character_count():
    chunks = _controller().process_file_content(
        file_content=[Document(page_content="abcdefghij", metadata={"source": "test"})],
        file_id="test.txt",
        chunk_size=4,
        overlap_size=1,
        chunking_strategy=ChunkingStrategyEnum.FIXED_SIZE,
    )

    assert [chunk.page_content for chunk in chunks] == ["abcd", "defg", "ghij"]
    assert all(chunk.metadata == {"source": "test"} for chunk in chunks)


def test_recursive_strategy_remains_the_default():
    chunks = _controller().process_file_content(
        file_content=[Document(page_content="alpha beta gamma", metadata={})],
        file_id="test.txt",
        chunk_size=7,
        overlap_size=0,
    )

    assert [chunk.page_content for chunk in chunks] == ["alpha", "beta", "gamma"]
    assert ProcessRequest().chunking_strategy == ChunkingStrategyEnum.RECURSIVE


def test_semantic_strategy_splits_at_embedding_distance_boundaries():
    class FakeEmbeddingClient:
        def embed_text(self, text, document_type=None):
            return [1.0, 0.0] if "Cats" in text else [0.0, 1.0]

    chunks = _controller(FakeEmbeddingClient()).process_file_content(
        file_content=[
            Document(
                page_content="Cats purr. Cats sleep. Markets rise. Bonds fall.",
                metadata={"source": "test"},
            )
        ],
        file_id="test.txt",
        chunk_size=100,
        overlap_size=0,
        chunking_strategy=ChunkingStrategyEnum.SEMANTIC,
    )

    assert [chunk.page_content for chunk in chunks] == [
        "Cats purr. Cats sleep.",
        "Markets rise. Bonds fall.",
    ]
    assert all(chunk.metadata == {"source": "test"} for chunk in chunks)


def test_semantic_strategy_requires_embeddings_and_respects_chunk_size():
    with pytest.raises(RuntimeError, match="requires a configured embedding client"):
        _controller().process_file_content(
            file_content=[Document(page_content="A sentence.", metadata={})],
            file_id="test.txt",
            chunking_strategy=ChunkingStrategyEnum.SEMANTIC,
        )

    class FakeEmbeddingClient:
        def embed_text(self, text, document_type=None):
            return [1.0, 0.0]

    chunks = _controller(FakeEmbeddingClient()).process_file_content(
        file_content=[
            Document(
                page_content="Cats purr softly every morning before breakfast.",
                metadata={},
            )
        ],
        file_id="test.txt",
        chunk_size=12,
        overlap_size=2,
        chunking_strategy=ChunkingStrategyEnum.SEMANTIC,
    )

    assert chunks
    assert all(len(chunk.page_content) <= 12 for chunk in chunks)

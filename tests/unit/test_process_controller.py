from langchain_core.documents import Document

from src.controllers.ProcessesController import ProcessController
from src.models.enums import ChunkingStrategyEnum
from src.routers.schemes.data import ProcessRequest


def _controller():
    controller = ProcessController.__new__(ProcessController)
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

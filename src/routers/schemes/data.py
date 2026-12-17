from pydantic import BaseModel

from models.enums import ChunkingStrategyEnum


class ProcessRequest(BaseModel):
    file_id: str | None = None
    chunk_size: int | None = 500
    overlap_size: int | None = 20
    do_reset: int | None = 0
    chunking_strategy: ChunkingStrategyEnum = ChunkingStrategyEnum.RECURSIVE

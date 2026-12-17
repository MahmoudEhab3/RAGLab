import os
import re
from math import floor

from langchain_community.document_loaders import (
    CSVLoader,
    PyMuPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

from models.enums import ChunkingStrategyEnum, ProcessingEnum
from stores.llm.LLMInterface import LLMInterface

from .BaseController import BaseController
from .ProjectController import ProjectController


class ProcessController(BaseController):
    def __init__(
        self, project_id: str, embedding_client: LLMInterface | None = None
    ):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)
        self.embedding_client = embedding_client

    def get_file_extension(self, file_id: str):
        return os.path.splitext(file_id)[-1]

    def get_file_loader(self, file_id: str):

        file_ext = self.get_file_extension(file_id=file_id)
        file_path = os.path.join(self.project_path, file_id)

        if not os.path.exists(file_path):
            return None

        if file_ext == ProcessingEnum.TXT.value:
            return TextLoader(file_path, encoding="utf-8")

        if file_ext == ProcessingEnum.PDF.value:
            return PyMuPDFLoader(file_path)

        if file_ext == ".csv":
            return CSVLoader(file_path, encoding="utf-8")

        return None

    def get_file_content(self, file_id: str):

        loader = self.get_file_loader(file_id=file_id)
        return loader.load() if loader else None

    def process_file_content(
        self,
        file_content: list,
        file_id: str,
        chunk_size: int = 500,
        overlap_size: int = 20,
        chunking_strategy: ChunkingStrategyEnum = ChunkingStrategyEnum.RECURSIVE,
    ):
        if chunk_size <= 0 or overlap_size < 0 or overlap_size >= chunk_size:
            raise ValueError(
                "chunk_size must be positive and overlap_size must be "
                "non-negative and smaller than chunk_size"
            )

        if chunking_strategy == ChunkingStrategyEnum.SEMANTIC:
            return self._semantic_chunks(
                file_content=file_content,
                chunk_size=chunk_size,
                overlap_size=overlap_size,
            )

        if chunking_strategy == ChunkingStrategyEnum.FIXED_SIZE:
            text_splitter = CharacterTextSplitter(
                separator="",
                chunk_size=chunk_size,
                chunk_overlap=overlap_size,
                length_function=len,
            )
        else:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap_size,
                length_function=len,
            )
        return text_splitter.split_documents(file_content)

    def _semantic_chunks(
        self,
        file_content: list[Document],
        chunk_size: int,
        overlap_size: int,
    ) -> list[Document]:
        if self.embedding_client is None:
            raise RuntimeError(
                "Semantic chunking requires a configured embedding client"
            )

        chunks = []
        sentence_pattern = re.compile(r"(?<=[.!?])\s+|\n+")
        for document in file_content:
            sentences = [
                sentence.strip()
                for sentence in sentence_pattern.split(document.page_content)
                if sentence.strip()
            ]
            segments = []
            size_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap_size,
                length_function=len,
            )
            for sentence in sentences:
                if len(sentence) > chunk_size:
                    segments.extend(size_splitter.split_text(sentence))
                else:
                    segments.append(sentence)

            if not segments:
                continue

            vectors = []
            for segment in segments:
                vector = self.embedding_client.embed_text(text=segment)
                if not vector:
                    raise RuntimeError("Embedding client failed to embed document text")
                vectors.append(vector)

            distances = [
                self._cosine_distance(vectors[index], vectors[index + 1])
                for index in range(len(vectors) - 1)
            ]
            threshold = self._percentile(distances, 95)

            current = segments[0]
            for index, segment in enumerate(segments[1:]):
                is_semantic_boundary = distances[index] > threshold
                exceeds_size = len(current) + 1 + len(segment) > chunk_size
                if is_semantic_boundary or exceeds_size:
                    chunks.append(
                        Document(page_content=current, metadata=document.metadata)
                    )
                    overlap = current[-overlap_size:] if overlap_size else ""
                    available_overlap = max(0, chunk_size - len(segment) - 1)
                    overlap = overlap[-available_overlap:] if available_overlap else ""
                    current = f"{overlap} {segment}".strip()
                else:
                    current = f"{current} {segment}"

            chunks.append(Document(page_content=current, metadata=document.metadata))

        return chunks

    @staticmethod
    def _cosine_distance(left: list[float], right: list[float]) -> float:
        if len(left) != len(right):
            raise RuntimeError("Embedding client returned vectors of different sizes")

        left_norm = sum(value * value for value in left) ** 0.5
        right_norm = sum(value * value for value in right) ** 0.5
        if left_norm == 0 or right_norm == 0:
            raise RuntimeError("Embedding client returned a zero-length vector")

        similarity = sum(a * b for a, b in zip(left, right, strict=True))
        return 1 - similarity / (left_norm * right_norm)

    @staticmethod
    def _percentile(values: list[float], percentile: int) -> float:
        if not values:
            return float("inf")

        ordered = sorted(values)
        position = (len(ordered) - 1) * percentile / 100
        lower = floor(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction

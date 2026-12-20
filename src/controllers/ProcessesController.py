import os

from langchain_community.document_loaders import (
    CSVLoader,
    PyMuPDFLoader,
    TextLoader,
)
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

from models.enums import ChunkingStrategyEnum, ProcessingEnum

from .BaseController import BaseController
from .ProjectController import ProjectController


class ProcessController(BaseController):
    def __init__(self, project_id: str):
        super().__init__()

        self.project_id = project_id
        self.project_path = ProjectController().get_project_path(project_id=project_id)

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

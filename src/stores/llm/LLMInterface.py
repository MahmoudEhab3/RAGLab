from abc import ABC, abstractmethod
from enum import Enum


class LLMInterface(ABC):
    enums: type[Enum]

    @abstractmethod
    def set_generation_model(self, model_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_embedding_model(self, model_id: str, embedding_size: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        chat_history: list | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str | None:
        raise NotImplementedError

    @abstractmethod
    def embed_text(
        self, text: str, document_type: str | None = None
    ) -> list[float] | None:
        raise NotImplementedError

    @abstractmethod
    def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        raise NotImplementedError

    @abstractmethod
    def construct_prompt(self, prompt: str, role: str) -> dict[str, str]:
        raise NotImplementedError

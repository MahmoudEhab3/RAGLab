import logging

import cohere

from ..LLMEnums import CoHereEnums, DocumentTypeEnum
from ..LLMInterface import LLMInterface


class CoHereProvider(LLMInterface):
    def __init__(
        self,
        api_key: str,
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ):

        self.enums = CoHereEnums
        self.api_key = api_key

        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id = None
        self.embedding_model_id = None
        self.embedding_size = None

        self.client = cohere.Client(api_key=self.api_key)
        self.logger = logging.getLogger(__name__)

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str):
        return text[: self.default_input_max_characters].strip()

    def generate_text(
        self,
        prompt: str,
        chat_history: list | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ):

        if chat_history is None:
            chat_history = []

        if not self.client:
            self.logger.error("CoHere client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Generation model for CoHere was not set")
            return None

        max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else self.default_generation_max_output_tokens
        )
        temperature = (
            temperature
            if temperature is not None
            else self.default_generation_temperature
        )

        response = self.client.chat(
            model=self.generation_model_id,
            chat_history=chat_history,
            message=self.process_text(prompt),
            temperature=temperature,
            max_tokens=max_output_tokens,
        )

        if not response or not response.text:
            self.logger.error("Error while generating text with CoHere")
            return None

        return response.text

    def embed_text(self, text: str, document_type: str | None = None):
        if not self.client:
            self.logger.error("CoHere client was not set")
            return None

        if not self.embedding_model_id:
            self.logger.error("Embedding model for CoHere was not set")
            return None

        input_type = CoHereEnums.DOCUMENT.value
        if document_type == DocumentTypeEnum.QUERY.value:
            input_type = CoHereEnums.QUERY.value

        response = self.client.embed(
            model=self.embedding_model_id,
            texts=[self.process_text(text)],
            input_type=input_type,
            embedding_types=["float"],
        )

        if not response or not response.embeddings:
            self.logger.error("Error while embedding text with CoHere")
            return None

        embeddings = response.embeddings
        if isinstance(embeddings, list):
            return embeddings[0]

        if not embeddings.float_:
            self.logger.error("Error while embedding text with CoHere")
            return None

        return embeddings.float_[0]

    def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        if not self.client:
            self.logger.error("CoHere client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Reranking model for CoHere was not set")
            return None

        if not documents:
            return []

        response = self.client.rerank(
            model=self.generation_model_id,
            query=query,
            documents=documents,
            top_n=len(documents),
            return_documents=False,
        )
        if not response or not response.results:
            self.logger.error("Error while reranking documents with CoHere")
            return None

        scores: list[float | None] = [None] * len(documents)
        for result in response.results:
            if result.index < 0 or result.index >= len(documents):
                raise ValueError("CoHere returned an invalid reranking document index")
            scores[result.index] = result.relevance_score

        if any(score is None for score in scores):
            raise ValueError("CoHere returned an incomplete reranking result")

        return [score for score in scores if score is not None]

    def construct_prompt(self, prompt: str, role: str):
        return {
            "role": role,
            "text": prompt,
        }

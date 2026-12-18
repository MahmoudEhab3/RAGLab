import logging

from openrouter import OpenRouter

from ..LLMEnums import DocumentTypeEnum, OpenRouterEnums
from ..LLMInterface import LLMInterface
from ..RerankingUtils import (
    RERANKING_SYSTEM_PROMPT,
    build_reranking_content,
    parse_reranking_scores,
)


class OpenRouterProvider(LLMInterface):
    def __init__(
        self,
        api_key: str,
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ) -> None:
        self.enums = OpenRouterEnums
        self.api_key = api_key

        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id: str | None = None
        self.embedding_model_id: str | None = None
        self.embedding_size: int | None = None

        self.client = OpenRouter(api_key=self.api_key)
        self.logger = logging.getLogger(__name__)

    def set_generation_model(self, model_id: str) -> None:
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int) -> None:
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str) -> str:
        return text[: self.default_input_max_characters].strip()

    def generate_text(
        self,
        prompt: str,
        chat_history: list | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str | None:
        if chat_history is None:
            chat_history = []

        if not self.client:
            self.logger.error("OpenRouter client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Generation model for OpenRouter was not set")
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

        messages = list(chat_history)
        messages.append(
            self.construct_prompt(
                prompt=self.process_text(prompt), role=OpenRouterEnums.USER.value
            )
        )
        response = self.client.chat.send(
            model=self.generation_model_id,
            messages=messages,
            max_tokens=max_output_tokens,
            temperature=temperature,
        )

        if not response or not response.choices:
            self.logger.error("Error while generating text with OpenRouter")
            return None

        content = response.choices[0].message.content
        if not isinstance(content, str):
            self.logger.error("OpenRouter returned no text content")
            return None

        return content

    def embed_text(
        self, text: str, document_type: str | None = None
    ) -> list[float] | None:
        if not self.client:
            self.logger.error("OpenRouter client was not set")
            return None

        if not self.embedding_model_id:
            self.logger.error("Embedding model for OpenRouter was not set")
            return None

        input_type = OpenRouterEnums.DOCUMENT.value
        if document_type == DocumentTypeEnum.QUERY.value:
            input_type = OpenRouterEnums.QUERY.value

        response = self.client.embeddings.generate(
            model=self.embedding_model_id,
            input=self.process_text(text),
            dimensions=self.embedding_size,
            encoding_format="float",
            input_type=input_type,
        )

        if not response or isinstance(response, str) or not response.data:
            self.logger.error("Error while embedding text with OpenRouter")
            return None

        embedding = response.data[0].embedding
        if not isinstance(embedding, list):
            self.logger.error("OpenRouter returned an unsupported embedding format")
            return None

        return embedding

    def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        if not self.client:
            self.logger.error("OpenRouter client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Reranking model for OpenRouter was not set")
            return None

        if not documents:
            return []

        response = self.client.chat.send(
            model=self.generation_model_id,
            messages=[
                {"role": "system", "content": RERANKING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_reranking_content(query, documents),
                },
            ],
            response_format={"type": "json_object"},
            max_tokens=max(32, len(documents) * 12),
            temperature=0,
        )
        if not response or not response.choices:
            self.logger.error("Error while reranking documents with OpenRouter")
            return None

        content = response.choices[0].message.content
        if not isinstance(content, str):
            self.logger.error("OpenRouter returned no reranking scores")
            return None

        return parse_reranking_scores(content, len(documents))

    def construct_prompt(self, prompt: str, role: str) -> dict[str, str]:
        return {
            "role": role,
            "content": prompt,
        }

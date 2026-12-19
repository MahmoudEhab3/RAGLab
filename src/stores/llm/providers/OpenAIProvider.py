from __future__ import annotations

import logging

from openai import OpenAI

from ..LLMEnums import OpenAIEnums
from ..LLMInterface import LLMInterface
from ..RerankingUtils import (
    RERANKING_SYSTEM_PROMPT,
    build_reranking_content,
    parse_reranking_scores,
)


class OpenAIProvider(LLMInterface):
    def __init__(
        self,
        api_key: str,
        api_url: str | None = None,
        default_input_max_characters: int = 1000,
        default_generation_max_output_tokens: int = 1000,
        default_generation_temperature: float = 0.1,
    ):

        self.enums = OpenAIEnums
        self.api_key = api_key
        self.api_url = api_url

        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id: str | None = None
        self.embedding_model_id: str | None = None
        self.embedding_size: int | None = None

        if self.api_url:
            self.client = OpenAI(api_key=self.api_key, base_url=self.api_url)
        else:
            self.client = OpenAI(api_key=self.api_key)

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
    ) -> str | None:

        if chat_history is None:
            chat_history = []

        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Generation model for OpenAI was not set")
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

        history = list(chat_history)
        history.append(
            self.construct_prompt(prompt=prompt, role=OpenAIEnums.USER.value)
        )

        response = self.client.chat.completions.create(
            model=self.generation_model_id,
            messages=history,
            max_tokens=max_output_tokens,
            temperature=temperature,
        )

        if (
            not response
            or not response.choices
            or len(response.choices) == 0
            or not response.choices[0].message
        ):
            self.logger.error("Error while generating text with OpenAI")
            return None

        content = response.choices[0].message.content
        return content if content is not None else None

    def embed_text(
        self, text: str, document_type: str | None = None
    ) -> list[float] | None:

        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.embedding_model_id:
            self.logger.error("Embedding model for OpenAI was not set")
            return None

        response = self.client.embeddings.create(
            model=self.embedding_model_id,
            input=text,
        )

        if (
            not response
            or not response.data
            or len(response.data) == 0
            or not response.data[0].embedding
        ):
            self.logger.error("Error while embedding text with OpenAI")
            return None

        return response.data[0].embedding

    def rerank(self, query: str, documents: list[str]) -> list[float] | None:
        if not self.client:
            self.logger.error("OpenAI client was not set")
            return None

        if not self.generation_model_id:
            self.logger.error("Reranking model for OpenAI was not set")
            return None

        if not documents:
            return []

        response = self.client.chat.completions.create(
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
        if not response.choices or response.choices[0].message is None:
            self.logger.error("Error while reranking documents with OpenAI")
            return None

        return parse_reranking_scores(
            response.choices[0].message.content, len(documents)
        )

    def construct_prompt(self, prompt: str, role: str) -> dict[str, str]:
        return {
            "role": role,
            "content": prompt,
        }

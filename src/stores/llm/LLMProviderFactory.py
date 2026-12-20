from typing import Protocol

from .LLMEnums import LLMEnums
from .providers.CoHereProvider import CoHereProvider
from .providers.OpenAIProvider import OpenAIProvider
from .providers.OpenRouterProvider import OpenRouterProvider


class LLMProviderConfig(Protocol):
    OPENAI_API_KEY: str | None
    OPENAI_API_URL: str | None
    COHERE_API_KEY: str | None
    OPENROUTER_API_KEY: str | None
    INPUT_DEFAULT_MAX_CHARACTERS: int | None
    GENERATION_DEFAULT_MAX_TOKENS: int | None
    GENERATION_DEFAULT_TEMPERATURE: float | None


class LLMProviderFactory:
    def __init__(self, config: LLMProviderConfig):
        self.config = config

    def create(self, provider: str):
        if provider == LLMEnums.OPENAI.value:
            if not self.config.OPENAI_API_KEY:
                return None
            return OpenAIProvider(
                api_key=self.config.OPENAI_API_KEY,
                api_url=self.config.OPENAI_API_URL,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS
                or 100,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS
                or 100,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE
                or 0.7,
            )

        if provider == LLMEnums.COHERE.value:
            if not self.config.COHERE_API_KEY:
                return None
            return CoHereProvider(
                api_key=self.config.COHERE_API_KEY,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS
                or 100,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS
                or 100,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE
                or 0.7,
            )

        if provider == LLMEnums.OPENROUTER.value:
            if not self.config.OPENROUTER_API_KEY:
                return None
            return OpenRouterProvider(
                api_key=self.config.OPENROUTER_API_KEY,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS
                or 100,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS
                or 100,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE
                or 0.7,
            )

        return None

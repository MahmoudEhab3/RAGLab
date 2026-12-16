from ..LLMEnums import OpenRouterEnums
from ..LLMInterface import LLMInterface


class OpenRouterProvider(LLMInterface):
    def __init__(self) -> None:
        super().__init__()
        self.enums = OpenRouterEnums

    def set_generation_model(self, model_id: str):
        raise NotImplementedError(
            "set_generation_model is not implemented for OpenRouterProvider"
        )

    def set_embedding_model(self, model_id: str, embedding_size: int):
        raise NotImplementedError(
            "set_embedding_model is not implemented for OpenRouterProvider"
        )

    def generate_text(
        self,
        prompt: str,
        chat_history: list | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str | None:
        raise NotImplementedError(
            "generate_text is not implemented for OpenRouterProvider"
        )

    def embed_text(
        self, text: str, document_type: str | None = None
    ) -> list[float] | None:
        raise NotImplementedError(
            "embed_text is not implemented for OpenRouterProvider"
        )

    def construct_prompt(self, prompt: str, role: str) -> dict[str, str]:
        raise NotImplementedError(
            "construct_prompt is not implemented for OpenRouterProvider"
        )

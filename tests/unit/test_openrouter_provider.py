from unittest.mock import MagicMock, patch

from src.stores.llm.LLMEnums import DocumentTypeEnum
from src.stores.llm.providers.OpenRouterProvider import OpenRouterProvider


def create_provider(default_input_max_characters: int = 1000):
    with patch(
        "src.stores.llm.providers.OpenRouterProvider.OpenRouter"
    ) as mock_openrouter:
        provider = OpenRouterProvider(
            api_key="test-openrouter-key",
            default_input_max_characters=default_input_max_characters,
            default_generation_max_output_tokens=128,
            default_generation_temperature=0.4,
        )

    return provider, mock_openrouter.return_value


def test_generate_text_sends_chat_history_and_prompt():
    provider, client = create_provider(default_input_max_characters=5)
    provider.set_generation_model("test-chat-model")
    response = MagicMock()
    response.choices[0].message.content = "generated answer"
    client.chat.send.return_value = response

    result = provider.generate_text(
        "prompt",
        chat_history=[{"role": "system", "content": "system instructions"}],
    )

    assert result == "generated answer"
    client.chat.send.assert_called_once_with(
        model="test-chat-model",
        messages=[
            {"role": "system", "content": "system instructions"},
            {"role": "user", "content": "promp"},
        ],
        max_tokens=128,
        temperature=0.4,
    )


def test_embed_text_uses_dimensions_and_query_input_type():
    provider, client = create_provider()
    provider.set_embedding_model("test-embedding-model", embedding_size=3)
    response = MagicMock()
    response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
    client.embeddings.generate.return_value = response

    result = provider.embed_text("search phrase", DocumentTypeEnum.QUERY.value)

    assert result == [0.1, 0.2, 0.3]
    client.embeddings.generate.assert_called_once_with(
        model="test-embedding-model",
        input="search phrase",
        dimensions=3,
        encoding_format="float",
        input_type="search_query",
    )


def test_generation_and_embedding_return_none_without_models():
    provider, client = create_provider()

    assert provider.generate_text("prompt") is None
    assert provider.embed_text("text") is None
    client.chat.send.assert_not_called()
    client.embeddings.generate.assert_not_called()


def test_rerank_returns_scores_for_query_document_pairs():
    provider, client = create_provider()
    provider.set_generation_model("test-rerank-model")
    response = MagicMock()
    response.choices[0].message.content = '{"scores": [0.2, 0.9]}'
    client.chat.send.return_value = response

    scores = provider.rerank("search phrase", ["first passage", "second passage"])

    assert scores == [0.2, 0.9]
    client.chat.send.assert_called_once()
    call = client.chat.send.call_args.kwargs
    assert call["model"] == "test-rerank-model"
    assert call["response_format"] == {"type": "json_object"}
    assert call["messages"][1]["content"] == (
        '{"query": "search phrase", "documents": ["first passage", "second passage"]}'
    )

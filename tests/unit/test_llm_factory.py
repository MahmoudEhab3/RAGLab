from unittest.mock import MagicMock, patch

from src.stores.llm.LLMEnums import LLMEnums
from src.stores.llm.LLMProviderFactory import LLMProviderFactory


def create_config(**overrides):
    config = MagicMock()
    config.OPENAI_API_KEY = "test-openai-key"
    config.OPENAI_API_URL = "https://test-openai.com"
    config.COHERE_API_KEY = "test-cohere-key"
    config.INPUT_DEFAULT_MAX_CHARACTERS = 500
    config.GENERATION_DEFAULT_MAX_TOKENS = 200
    config.GENERATION_DEFAULT_TEMPERATURE = 0.5

    for key, value in overrides.items():
        setattr(config, key, value)

    return config


def test_create_openai_provider():
    config = create_config()

    with patch("src.stores.llm.LLMProviderFactory.OpenAIProvider") as mock_provider:
        factory = LLMProviderFactory(config)
        result = factory.create(LLMEnums.OPENAI.value)

        mock_provider.assert_called_once_with(
            api_key="test-openai-key",
            api_url="https://test-openai.com",
            default_input_max_characters=500,
            default_generation_max_output_tokens=200,
            default_generation_temperature=0.5,
        )

        assert result == mock_provider.return_value


def test_create_cohere_provider():
    config = create_config()

    with patch("src.stores.llm.LLMProviderFactory.CoHereProvider") as mock_provider:
        factory = LLMProviderFactory(config)
        result = factory.create(LLMEnums.COHERE.value)

        mock_provider.assert_called_once()
        assert result == mock_provider.return_value


def test_create_openrouter_provider():
    config = create_config(OPENROUTER_API_KEY="test-openrouter-key")

    with patch("src.stores.llm.LLMProviderFactory.OpenRouterProvider") as mock_provider:
        factory = LLMProviderFactory(config)
        result = factory.create(LLMEnums.OPENROUTER.value)

        mock_provider.assert_called_once_with(
            api_key="test-openrouter-key",
            default_input_max_characters=500,
            default_generation_max_output_tokens=200,
            default_generation_temperature=0.5,
        )
        assert result == mock_provider.return_value


def test_missing_openai_api_key():
    config = create_config(OPENAI_API_KEY=None)

    factory = LLMProviderFactory(config)

    with patch("src.stores.llm.LLMProviderFactory.OpenAIProvider") as mock:
        result = factory.create(LLMEnums.OPENAI.value)

        assert result is None
        mock.assert_not_called()


def test_missing_cohere_api_key():
    config = create_config(COHERE_API_KEY=None)

    factory = LLMProviderFactory(config)

    with patch("src.stores.llm.LLMProviderFactory.CoHereProvider") as mock:
        result = factory.create(LLMEnums.COHERE.value)

        assert result is None
        mock.assert_not_called()


def test_missing_openrouter_api_key():
    config = create_config(OPENROUTER_API_KEY=None)
    factory = LLMProviderFactory(config)

    with patch("src.stores.llm.LLMProviderFactory.OpenRouterProvider") as mock_provider:
        result = factory.create(LLMEnums.OPENROUTER.value)

        assert result is None
        mock_provider.assert_not_called()


def test_unsupported_provider():
    config = create_config()
    factory = LLMProviderFactory(config)

    assert factory.create("UNKNOWN") is None

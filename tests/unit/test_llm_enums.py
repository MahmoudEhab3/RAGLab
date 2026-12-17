from src.stores.llm.LLMEnums import LLMEnums


def test_openai_enum():
    assert LLMEnums.OPENAI.value == "OPENAI"


def test_cohere_enum():
    assert LLMEnums.COHERE.value == "COHERE"


def test_openrouter_enum():
    assert LLMEnums.OPENROUTER.value == "OPENROUTER"


def test_enum_lookup():
    assert LLMEnums("OPENAI") == LLMEnums.OPENAI

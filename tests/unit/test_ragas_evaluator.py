import asyncio
from types import SimpleNamespace

import pytest

from src.controllers.RAGASEvaluator import CohereRagasLLM, RAGASEvaluator


class FakeClient:
    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        self.closed = False

    async def close(self):
        self.closed = True


class FakeMetric:
    def __init__(self, value):
        self.value = value
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        return type("MetricResult", (), {"value": self.value})()


def test_ragas_evaluator_scores_context_precision_and_recall(monkeypatch):
    precision = FakeMetric(0.75)
    recall = FakeMetric(0.5)
    created_clients = []

    def create_client(api_key, base_url):
        client = FakeClient(api_key, base_url)
        created_clients.append(client)
        return client

    monkeypatch.setattr("src.controllers.RAGASEvaluator.AsyncOpenAI", create_client)
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.llm_factory",
        lambda model_id, client: (model_id, client),
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.ContextPrecision",
        lambda llm: SimpleNamespace(llm=llm),
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.ContextRecall",
        lambda llm: SimpleNamespace(llm=llm),
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.ContextPrecision",
        lambda llm: precision,
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.ContextRecall",
        lambda llm: recall,
    )

    evaluator = RAGASEvaluator(
        api_key="judge-key",
        model_id="judge-model",
        api_url="https://judge.example/v1",
    )
    scores = asyncio.run(
        evaluator.evaluate(
            question="What is RAG?",
            reference="RAG retrieves evidence for generation.",
            retrieved_contexts=["RAG retrieves evidence."],
        )
    )

    expected_sample = {
        "user_input": "What is RAG?",
        "reference": "RAG retrieves evidence for generation.",
        "retrieved_contexts": ["RAG retrieves evidence."],
    }
    assert scores == {"context_precision": 0.75, "context_recall": 0.5}
    assert precision.calls == [expected_sample]
    assert recall.calls == [expected_sample]
    assert created_clients[0].api_key == "judge-key"
    assert created_clients[0].base_url == "https://judge.example/v1"

    precision.value = float("nan")
    with pytest.raises(RuntimeError, match="invalid evaluation score"):
        asyncio.run(
            evaluator.evaluate(
                question="What is RAG?",
                reference="RAG retrieves evidence for generation.",
                retrieved_contexts=["RAG retrieves evidence."],
            )
        )
    asyncio.run(evaluator.close())
    assert created_clients[0].closed


def test_ragas_evaluator_scores_empty_retrieval_as_zero():
    evaluator = RAGASEvaluator(api_key="judge-key", model_id="judge-model")

    scores = asyncio.run(
        evaluator.evaluate(
            question="What is RAG?",
            reference="RAG retrieves evidence for generation.",
            retrieved_contexts=[],
        )
    )
    asyncio.run(evaluator.close())

    assert scores == {"context_precision": 0.0, "context_recall": 0.0}


def test_ragas_evaluator_supports_openrouter_by_default(monkeypatch):
    created_clients = []

    def create_client(api_key, base_url):
        client = FakeClient(api_key, base_url)
        created_clients.append(client)
        return client

    monkeypatch.setattr("src.controllers.RAGASEvaluator.AsyncOpenAI", create_client)
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.llm_factory",
        lambda model_id, client: (model_id, client),
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.ContextPrecision",
        lambda llm: SimpleNamespace(llm=llm),
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.ContextRecall",
        lambda llm: SimpleNamespace(llm=llm),
    )

    evaluator = RAGASEvaluator(
        api_key="router-key",
        model_id="provider/model",
        backend="OPENROUTER",
    )

    assert created_clients[0].base_url == "https://openrouter.ai/api/v1"
    assert evaluator.context_precision.llm == ("provider/model", created_clients[0])


def test_ragas_evaluator_supports_cohere_structured_outputs(monkeypatch):
    class FakeCohereClient:
        def __init__(self, api_key, httpx_client):
            self.api_key = api_key
            self.httpx_client = httpx_client

    clients = []
    patched_client = object()

    def create_client(api_key, httpx_client):
        client = FakeCohereClient(api_key, httpx_client)
        clients.append(client)
        return client

    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.cohere.AsyncClientV2",
        create_client,
    )
    monkeypatch.setattr(
        "src.controllers.RAGASEvaluator.instructor.from_cohere",
        lambda client, mode: patched_client,
    )

    evaluator = RAGASEvaluator(
        api_key="cohere-key",
        model_id="command-model",
        backend="COHERE",
    )
    judge_llm = evaluator.context_precision.llm

    assert clients[0].api_key == "cohere-key"
    assert isinstance(judge_llm, CohereRagasLLM)
    assert judge_llm.client is patched_client
    assert judge_llm.provider == "cohere"
    assert "top_p" not in judge_llm._map_provider_params()
    asyncio.run(evaluator.close())
    assert clients[0].httpx_client.is_closed


def test_ragas_evaluator_rejects_unsupported_provider():
    with pytest.raises(ValueError, match="RAGAS_BACKEND"):
        RAGASEvaluator(
            api_key="judge-key",
            model_id="judge-model",
            backend="unsupported",
        )

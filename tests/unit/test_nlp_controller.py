import pytest

from src.controllers.NLPController import NLPController, SearchModeEnum
from src.models.db_schemes import Project, RetrievedDocument
from src.routers.schemes.nlp import SearchRequest


class FakeEmbeddingClient:
    def __init__(self):
        self.calls = []

    def embed_text(self, text, document_type=None):
        self.calls.append((text, document_type))
        return [0.1, 0.2]


class FakeVectorDBClient:
    def __init__(self):
        self.calls = []

    def search_by_text(self, **kwargs):
        self.calls.append(("bm25", kwargs))
        return ["bm25 result"]

    def search_hybrid(self, **kwargs):
        self.calls.append(("hybrid", kwargs))
        return ["hybrid result"]

    def search_by_vector(self, **kwargs):
        self.calls.append(("vector", kwargs))
        return ["vector result"]


class FakeRerankingClient:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def rerank(self, query, documents):
        self.calls.append((query, documents))
        return self.scores


class FakeQueryRewriterClient:
    class Enums:
        class SYSTEM:
            value = "system"

    def __init__(self, rewritten_query):
        self.rewritten_query = rewritten_query
        self.prompts = []
        self.generation_calls = []
        self.enums = self.Enums

    def construct_prompt(self, prompt, role):
        self.prompts.append((prompt, role))
        return {"role": role, "content": prompt}

    def generate_text(self, prompt, chat_history):
        self.generation_calls.append((prompt, chat_history))
        return self.rewritten_query


class FakeTemplateParser:
    def get(self, group, key, variables=None):
        if key == "system_prompt":
            return "Rewrite queries"
        if key == "user_prompt":
            return f"Rewrite: {(variables or {}).get('query', '')}"
        return None


class FakeRetrievedVectorDBClient:
    def __init__(self):
        self.calls = []

    def search_by_vector(self, **kwargs) -> list[RetrievedDocument]:
        self.calls.append(("vector", kwargs))
        return [
            RetrievedDocument(score=0.9, text="first"),
            RetrievedDocument(score=0.8, text="second"),
            RetrievedDocument(score=0.7, text="third"),
        ]


@pytest.mark.parametrize("search_mode", list(SearchModeEnum))
def test_search_request_accepts_each_search_mode(search_mode):
    request = SearchRequest(text="search terms", search_mode=search_mode)

    assert request.search_mode == search_mode


def test_bm25_search_does_not_generate_dense_embedding():
    vector_client = FakeVectorDBClient()
    embedding_client = FakeEmbeddingClient()
    controller = NLPController(vector_client, None, embedding_client, None)

    results = controller.search_vector_db_collection(
        project=Project(_id=None, project_id="test"),
        text="search terms",
        search_mode=SearchModeEnum.BM25,
    )

    assert results == ["bm25 result"]
    assert embedding_client.calls == []
    assert vector_client.calls == [
        (
            "bm25",
            {
                "collection_name": "collection_test",
                "text": "search terms",
                "limit": 10,
            },
        )
    ]


def test_hybrid_search_uses_dense_embedding_and_qdrant_hybrid_query():
    vector_client = FakeVectorDBClient()
    embedding_client = FakeEmbeddingClient()
    controller = NLPController(vector_client, None, embedding_client, None)

    results = controller.search_vector_db_collection(
        project=Project(_id=None, project_id="test"),
        text="search terms",
        limit=4,
        search_mode=SearchModeEnum.HYBRID,
    )

    assert results == ["hybrid result"]
    assert embedding_client.calls == [("search terms", "query")]
    assert vector_client.calls == [
        (
            "hybrid",
            {
                "collection_name": "collection_test",
                "text": "search terms",
                "vector": [0.1, 0.2],
                "limit": 4,
            },
        )
    ]


def test_search_reranks_candidate_pool_and_returns_requested_limit():
    vector_client = FakeRetrievedVectorDBClient()
    embedding_client = FakeEmbeddingClient()
    reranking_client = FakeRerankingClient([0.1, 0.9, 0.5])
    controller = NLPController(
        vector_client,
        None,
        embedding_client,
        None,
        reranking_client=reranking_client,
        reranking_candidate_limit=3,
    )

    results = controller.search_vector_db_collection(
        project=Project(_id=None, project_id="test"),
        text="search terms",
        limit=2,
    )

    assert results is not False
    assert [(result.text, result.score) for result in results] == [
        ("second", 0.9),
        ("third", 0.5),
    ]
    assert reranking_client.calls == [("search terms", ["first", "second", "third"])]
    assert vector_client.calls == [
        (
            "vector",
            {
                "collection_name": "collection_test",
                "vector": [0.1, 0.2],
                "limit": 3,
            },
        )
    ]


def test_query_is_rewritten_before_bm25_retrieval():
    vector_client = FakeVectorDBClient()
    query_rewriter = FakeQueryRewriterClient("rewritten search terms")
    controller = NLPController(
        vector_client,
        None,
        FakeEmbeddingClient(),
        FakeTemplateParser(),
        query_rewriter_client=query_rewriter,
    )

    controller.search_vector_db_collection(
        project=Project(_id=None, project_id="test"),
        text="original search terms",
        search_mode=SearchModeEnum.BM25,
    )

    assert vector_client.calls == [
        (
            "bm25",
            {
                "collection_name": "collection_test",
                "text": "rewritten search terms",
                "limit": 10,
            },
        )
    ]
    assert query_rewriter.generation_calls == [
        (
            "Rewrite: original search terms",
            [{"role": "system", "content": "Rewrite queries"}],
        )
    ]


def test_query_rewriter_rejects_empty_response():
    controller = NLPController(
        FakeVectorDBClient(),
        None,
        FakeEmbeddingClient(),
        FakeTemplateParser(),
        query_rewriter_client=FakeQueryRewriterClient("  "),
    )

    with pytest.raises(RuntimeError, match="empty result"):
        controller.rewrite_query("search terms")

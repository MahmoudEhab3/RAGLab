from datetime import UTC, datetime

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

        class USER:
            value = "user"

        class ASSISTANT:
            value = "assistant"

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


def test_search_returns_empty_list_when_index_has_no_results():
    class EmptyVectorDBClient:
        def search_by_vector(self, **kwargs):
            return []

    controller = NLPController(EmptyVectorDBClient(), None, FakeEmbeddingClient(), None)

    results = controller.search_vector_db_collection(
        project=Project(_id=None, project_id="test"),
        text="search terms",
    )

    assert results == []


def test_search_reports_embedding_failure():
    class FailedEmbeddingClient:
        def embed_text(self, text, document_type=None):
            return None

    controller = NLPController(
        FakeVectorDBClient(), None, FailedEmbeddingClient(), None
    )

    results = controller.search_vector_db_collection(
        project=Project(_id=None, project_id="test"),
        text="search terms",
    )

    assert results is False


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
        rerank=True,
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
        rewrite=True,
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


def test_answer_passes_rerank_and_rewritten_query_to_search():
    query_rewriter = FakeQueryRewriterClient("rewritten search terms")
    controller = NLPController(
        FakeVectorDBClient(),
        None,
        FakeEmbeddingClient(),
        FakeTemplateParser(),
        query_rewriter_client=query_rewriter,
    )
    searches = []
    controller.search_vector_db_collection = lambda *args, **kwargs: (
        searches.append(kwargs) or []
    )

    answer, full_prompt, chat_history = controller.answer_rag_question(
        project=Project(_id=None, project_id="test"),
        query="original search terms",
        rerank=True,
        rewrite=True,
    )

    assert (answer, full_prompt, chat_history) == (None, None, None)
    assert searches[0]["text"] == "rewritten search terms"
    assert searches[0]["rerank"] is True
    assert query_rewriter.generation_calls == [
        (
            "Rewrite: original search terms",
            [{"role": "system", "content": "Rewrite queries"}],
        )
    ]


def test_query_rewriter_uses_only_the_last_two_history_messages():
    query_rewriter = FakeQueryRewriterClient("standalone question")
    controller = NLPController(
        FakeVectorDBClient(),
        None,
        FakeEmbeddingClient(),
        FakeTemplateParser(),
        query_rewriter_client=query_rewriter,
    )

    rewritten = controller.rewrite_query(
        "current question",
        history=[
            ("user", "old user message"),
            ("assistant", "old assistant response"),
            ("user", "recent user message"),
            ("assistant", "recent assistant response"),
        ],
    )

    assert rewritten == "standalone question"
    assert query_rewriter.generation_calls == [
        (
            "Rewrite: current question",
            [
                {"role": "system", "content": "Rewrite queries"},
                {"role": "user", "content": "recent user message"},
                {"role": "assistant", "content": "recent assistant response"},
            ],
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


def test_collection_info_encodes_qdrant_datetimes():
    class CollectionInfoVectorDBClient:
        def get_collection_info(self, collection_name):
            return {"created_at": datetime(2026, 12, 19, tzinfo=UTC)}

    controller = NLPController(
        CollectionInfoVectorDBClient(), None, FakeEmbeddingClient(), None
    )

    result = controller.get_vector_db_collection_info(
        Project(_id=None, project_id="test")
    )

    assert result == {"created_at": "2026-12-19T00:00:00+00:00"}

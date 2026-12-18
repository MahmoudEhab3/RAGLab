import pytest

from src.controllers.NLPController import NLPController, SearchModeEnum
from src.models.db_schemes import Project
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

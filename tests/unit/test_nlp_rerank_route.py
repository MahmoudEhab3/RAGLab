import asyncio
import json
from types import SimpleNamespace

from fastapi import FastAPI, Request

import src.routers.nlp as nlp_router
from src.models.db_schemes import RetrievedDocument
from src.routers.schemes.nlp import (
    ConversationMessage,
    QueryRewriteRequest,
    RerankRequest,
)


class FakeProjectModel:
    @classmethod
    async def create_instance(cls, db_client):
        return cls()

    async def get_project_or_create_one(self, project_id):
        return SimpleNamespace(id=1, project_id=project_id)


class FakeNLPController:
    def __init__(self, **kwargs):
        self.searches = []
        self.rewrites = []

    def search_vector_db_collection(self, **kwargs):
        self.searches.append(kwargs)
        return [
            RetrievedDocument(score=0.92, text="reranked result"),
            RetrievedDocument(score=0.74, text="second result"),
        ]

    def rewrite_query(self, query, history=None):
        self.rewrites.append((query, history))
        return "rewritten query"


def make_request(state: SimpleNamespace) -> Request:
    app = FastAPI()
    app.state.__dict__.update(vars(state))
    return Request(
        {
            "type": "http",
            "app": app,
            "headers": [],
            "method": "POST",
            "path": "/api/v1/nlp/index/rerank/demo",
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
            "scheme": "http",
        }
    )


def test_rerank_endpoint_returns_ranked_results(monkeypatch):
    controller = FakeNLPController()
    state = SimpleNamespace(
        reranking_client=object(),
        db_client=object(),
        vectordb_client=object(),
        generation_client=object(),
        embedding_client=object(),
        template_parser=object(),
        reranking_candidate_limit=20,
        query_rewriter_client=None,
    )
    monkeypatch.setattr(nlp_router, "ProjectModel", FakeProjectModel)
    monkeypatch.setattr(nlp_router, "NLPController", lambda **kwargs: controller)

    response = asyncio.run(
        nlp_router.rerank_index(
            request=make_request(state),
            project_id="demo",
            rerank_request=RerankRequest(
                text="search query",
                history=[
                    ConversationMessage(role="user", content="previous question"),
                    ConversationMessage(role="assistant", content="previous answer"),
                ],
            ),
        )
    )
    payload = json.loads(bytes(response.body))

    assert response.status_code == 200
    assert payload["signal"] == "reranking_success"
    assert [result["text"] for result in payload["results"]] == [
        "reranked result",
        "second result",
    ]
    assert [result["rank"] for result in payload["results"]] == [1, 2]
    assert [result["rerank_score"] for result in payload["results"]] == [0.92, 0.74]
    assert controller.searches[0]["limit"] == 20
    assert controller.searches[0]["rerank"] is True
    assert controller.searches[0]["rewrite"] is False
    assert controller.searches[0]["history"] == [
        ("user", "previous question"),
        ("assistant", "previous answer"),
    ]


def test_rerank_endpoint_reports_unconfigured_provider():
    response = asyncio.run(
        nlp_router.rerank_index(
            request=make_request(SimpleNamespace(reranking_client=None)),
            project_id="demo",
            rerank_request=RerankRequest(text="search query"),
        )
    )

    assert response.status_code == 503
    assert json.loads(bytes(response.body)) == {"signal": "reranking_not_configured"}


def test_query_rewrite_endpoint_accepts_history(monkeypatch):
    controller = FakeNLPController()
    state = SimpleNamespace(
        reranking_client=None,
        vectordb_client=object(),
        generation_client=object(),
        embedding_client=object(),
        template_parser=object(),
        reranking_candidate_limit=20,
        query_rewriter_client=object(),
    )
    monkeypatch.setattr(nlp_router, "NLPController", lambda **kwargs: controller)

    response = asyncio.run(
        nlp_router.rewrite_query(
            request=make_request(state),
            rewrite_request=QueryRewriteRequest(
                text="What about that?",
                history=[
                    ConversationMessage(role="user", content="Old question"),
                    ConversationMessage(role="assistant", content="Old answer"),
                    ConversationMessage(role="user", content="Recent question"),
                ],
            ),
        )
    )
    payload = json.loads(bytes(response.body))

    assert payload["rewritten_query"] == "rewritten query"
    assert payload["history_messages_used"] == 2
    assert controller.rewrites == [
        (
            "What about that?",
            [
                ("assistant", "Old answer"),
                ("user", "Recent question"),
            ],
        )
    ]

import asyncio
import json

from fastapi import FastAPI, Request
from qdrant_client.http.exceptions import ResponseHandlingException

import src.routers.nlp as nlp_router
from src.routers.schemes.nlp import PushRequest


class FakeProjectModel:
    @classmethod
    async def create_instance(cls, db_client):
        return cls()

    async def get_project_or_create_one(self, project_id):
        return type("Project", (), {"id": 1, "project_id": project_id})()


class FakeChunkModel:
    @classmethod
    async def create_instance(cls, db_client):
        return cls()

    async def get_poject_chunks(self, project_id, page_no):
        return [object()] if page_no == 1 else []


class FailingNLPController:
    def __init__(self, **kwargs):
        pass

    def index_into_vector_db(self, **kwargs):
        raise ResponseHandlingException(RuntimeError("Qdrant is unavailable"))


def test_index_project_returns_503_if_qdrant_is_unreachable(monkeypatch):
    app = FastAPI()
    app.state.db_client = object()
    app.state.vectordb_client = object()
    app.state.generation_client = object()
    app.state.embedding_client = object()
    app.state.template_parser = object()
    app.state.reranking_client = None
    app.state.reranking_candidate_limit = 20
    app.state.query_rewriter_client = None
    request = Request(
        {
            "type": "http",
            "app": app,
            "headers": [],
            "method": "POST",
            "path": "/api/v1/nlp/index/push/demo",
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
            "scheme": "http",
        }
    )
    monkeypatch.setattr(nlp_router, "ProjectModel", FakeProjectModel)
    monkeypatch.setattr(nlp_router, "ChunkModel", FakeChunkModel)
    monkeypatch.setattr(nlp_router, "NLPController", FailingNLPController)

    response = asyncio.run(
        nlp_router.index_project(
            request=request,
            project_id="demo",
            push_request=PushRequest(),
        )
    )

    assert response.status_code == 503
    assert json.loads(bytes(response.body))["signal"] == "vectordb_unavailable"

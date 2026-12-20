import asyncio
import json
from types import SimpleNamespace

from fastapi import FastAPI, Request

import src.routers.nlp as nlp_router
from src.controllers.NLPController import SearchModeEnum
from src.routers.schemes.nlp import (
    ConversationMessage,
    EvaluationCase,
    EvaluationRequest,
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

    def search_vector_db_collection(self, **kwargs):
        self.searches.append(kwargs)
        return [SimpleNamespace(text="retrieved evidence")]


class FakeEvaluator:
    def __init__(self):
        self.calls = []

    async def evaluate(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "context_precision": 0.8,
            "context_recall": 0.6,
        }


def make_request(state: SimpleNamespace) -> Request:
    app = FastAPI()
    app.state.__dict__.update(vars(state))
    return Request(
        {
            "type": "http",
            "app": app,
            "headers": [],
            "method": "POST",
            "path": "/api/v1/nlp/evaluate/demo",
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 50000),
            "scheme": "http",
        }
    )


def test_evaluate_retrieval_returns_per_question_and_average_scores(monkeypatch):
    evaluator = FakeEvaluator()
    controller = FakeNLPController()
    state = SimpleNamespace(
        ragas_evaluator=evaluator,
        db_client=object(),
        vectordb_client=object(),
        generation_client=object(),
        embedding_client=object(),
        template_parser=object(),
        reranking_client=None,
        reranking_candidate_limit=20,
        query_rewriter_client=None,
    )
    request = make_request(state)
    monkeypatch.setattr(nlp_router, "ProjectModel", FakeProjectModel)
    monkeypatch.setattr(nlp_router, "NLPController", lambda **kwargs: controller)

    response = asyncio.run(
        nlp_router.evaluate_retrieval(
            request=request,
            project_id="demo",
            evaluation_request=EvaluationRequest(
                cases=[
                    EvaluationCase(
                        question="first?",
                        reference="first reference",
                        history=[
                            ConversationMessage(
                                role="user", content="prior conversation"
                            )
                        ],
                    ),
                    EvaluationCase(question="second?", reference="second reference"),
                ],
                limit=3,
                search_mode=SearchModeEnum.HYBRID,
            ),
        )
    )
    payload = json.loads(bytes(response.body))

    assert payload["evaluated_cases"] == 2
    assert payload["average_metrics"] == {
        "context_precision": 0.8,
        "context_recall": 0.6,
    }
    assert [result["retrieved_context_count"] for result in payload["results"]] == [
        1,
        1,
    ]
    assert len(controller.searches) == 2
    assert all(search["limit"] == 3 for search in controller.searches)
    assert all(
        search["search_mode"].value == "hybrid" for search in controller.searches
    )
    assert controller.searches[0]["history"] == [("user", "prior conversation")]
    assert controller.searches[1]["history"] == []
    assert [call["question"] for call in evaluator.calls] == ["first?", "second?"]


def test_evaluate_retrieval_reports_unconfigured_judge():
    request = make_request(SimpleNamespace(ragas_evaluator=None))

    response = asyncio.run(
        nlp_router.evaluate_retrieval(
            request=request,
            project_id="demo",
            evaluation_request=EvaluationRequest(
                cases=[EvaluationCase(question="question", reference="answer")]
            ),
        )
    )

    assert response.status_code == 503
    assert (
        json.loads(bytes(response.body))["signal"] == "ragas_evaluator_not_configured"
    )

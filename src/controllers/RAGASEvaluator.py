import math
from typing import Any

import cohere
import httpx
import instructor
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.llms.base import InstructorLLM
from ragas.metrics.collections import ContextPrecision, ContextRecall


class CohereRagasLLM(InstructorLLM):
    def _map_provider_params(self) -> dict[str, Any]:
        params = super()._map_provider_params()
        params.pop("top_p", None)
        return params


class RAGASEvaluator:
    def __init__(
        self,
        api_key: str,
        model_id: str,
        backend: str = "OPENAI",
        api_url: str | None = None,
    ) -> None:
        backend = backend.upper()
        self.http_client: httpx.AsyncClient | None = None
        if backend in {"OPENAI", "OPENROUTER"}:
            base_url = api_url
            if backend == "OPENROUTER":
                base_url = base_url or "https://openrouter.ai/api/v1"
            self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
            judge_llm = llm_factory(model_id, client=self.client)
        elif backend == "COHERE":
            if api_url:
                raise ValueError("RAGAS_API_URL is not supported with Cohere")
            self.http_client = httpx.AsyncClient()
            self.client = cohere.AsyncClientV2(
                api_key=api_key,
                httpx_client=self.http_client,
            )
            instructor_client = instructor.from_cohere(
                self.client,
                mode=instructor.Mode.TOOLS,
            )
            judge_llm = CohereRagasLLM(
                client=instructor_client,
                model=model_id,
                provider="cohere",
            )
        else:
            raise ValueError("RAGAS_BACKEND must be OPENAI, COHERE, or OPENROUTER")

        self.context_precision = ContextPrecision(llm=judge_llm)
        self.context_recall = ContextRecall(llm=judge_llm)

    async def evaluate(
        self, question: str, reference: str, retrieved_contexts: list[str]
    ) -> dict[str, float]:
        if not retrieved_contexts:
            return {"context_precision": 0.0, "context_recall": 0.0}

        precision = await self.context_precision.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )
        recall = await self.context_recall.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=retrieved_contexts,
        )
        scores = {
            "context_precision": float(precision.value),
            "context_recall": float(recall.value),
        }
        if any(
            not math.isfinite(score) or not 0 <= score <= 1 for score in scores.values()
        ):
            raise RuntimeError("RAGAS returned an invalid evaluation score")

        return scores

    async def close(self) -> None:
        if self.http_client is not None:
            await self.http_client.aclose()
            return

        close = getattr(self.client, "close", None)
        if close is not None:
            await close()

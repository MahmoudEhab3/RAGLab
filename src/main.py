from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient

from helpers.config import get_settings
from routers import data, nlp
from routers.routes import router as base_router
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.llm.templates.template_parser import TemplateParser
from stores.vectordb.vectorDBProviderFactory import VectorDBProviderFactory
from utils import setup_metrics


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    mongo_conn = AsyncIOMotorClient(settings.mongo_url)
    vectordb_client = None
    ragas_evaluator = None

    try:
        app.state.db_client = mongo_conn[settings.mongo_db_name]

        llm_provider_factory = LLMProviderFactory(settings)
        vectordb_provider_factory = VectorDBProviderFactory(settings)

        generation_client = llm_provider_factory.create(
            provider=settings.GENERATION_BACKEND
        )
        if generation_client is None:
            raise RuntimeError(
                f"Could not create generation provider: {settings.GENERATION_BACKEND}"
            )
        if not settings.GENERATION_MODEL_ID:
            raise RuntimeError("GENERATION_MODEL_ID must be configured")
        generation_client.set_generation_model(model_id=settings.GENERATION_MODEL_ID)
        app.state.generation_client = generation_client

        reranking_client = None
        if settings.RERANKING_BACKEND:
            if not settings.RERANKING_MODEL_ID:
                raise RuntimeError(
                    "RERANKING_MODEL_ID must be configured when reranking is enabled"
                )
            reranking_client = llm_provider_factory.create(
                provider=settings.RERANKING_BACKEND
            )
            if reranking_client is None:
                raise RuntimeError(
                    f"Could not create reranking provider: {settings.RERANKING_BACKEND}"
                )
            reranking_client.set_generation_model(model_id=settings.RERANKING_MODEL_ID)
        app.state.reranking_client = reranking_client
        app.state.reranking_candidate_limit = settings.RERANKING_CANDIDATE_LIMIT

        query_rewriter_client = None
        if settings.QUERY_REWRITER_BACKEND:
            if not settings.QUERY_REWRITER_MODEL_ID:
                raise RuntimeError(
                    "QUERY_REWRITER_MODEL_ID must be configured when query rewriting is enabled"
                )
            query_rewriter_client = llm_provider_factory.create(
                provider=settings.QUERY_REWRITER_BACKEND
            )
            if query_rewriter_client is None:
                raise RuntimeError(
                    "Could not create query rewriter provider: "
                    f"{settings.QUERY_REWRITER_BACKEND}"
                )
            query_rewriter_client.set_generation_model(
                model_id=settings.QUERY_REWRITER_MODEL_ID
            )
        app.state.query_rewriter_client = query_rewriter_client

        if (
            settings.RAGAS_BACKEND
            or settings.RAGAS_API_KEY
            or settings.RAGAS_MODEL_ID
            or settings.RAGAS_API_URL
        ):
            ragas_backend = (settings.RAGAS_BACKEND or "OPENAI").upper()
            provider_keys = {
                "OPENAI": settings.OPENAI_API_KEY,
                "COHERE": settings.COHERE_API_KEY,
                "OPENROUTER": settings.OPENROUTER_API_KEY,
            }
            if ragas_backend not in provider_keys:
                raise RuntimeError(
                    "RAGAS_BACKEND must be OPENAI, COHERE, or OPENROUTER"
                )
            ragas_api_key = settings.RAGAS_API_KEY or provider_keys[ragas_backend]
            if not ragas_api_key or not settings.RAGAS_MODEL_ID:
                raise RuntimeError(
                    "Configure a provider API key and RAGAS_MODEL_ID for the selected RAGAS_BACKEND"
                )
            from controllers.RAGASEvaluator import RAGASEvaluator

            ragas_evaluator = RAGASEvaluator(
                api_key=ragas_api_key,
                model_id=settings.RAGAS_MODEL_ID,
                backend=ragas_backend,
                api_url=settings.RAGAS_API_URL or None,
            )
        app.state.ragas_evaluator = ragas_evaluator

        embedding_client = llm_provider_factory.create(
            provider=settings.EMBEDDING_BACKEND
        )
        if embedding_client is None:
            raise RuntimeError(
                f"Could not create embedding provider: {settings.EMBEDDING_BACKEND}"
            )
        if not settings.EMBEDDING_MODEL_ID or settings.EMBEDDING_MODEL_SIZE is None:
            raise RuntimeError(
                "EMBEDDING_MODEL_ID and EMBEDDING_MODEL_SIZE must be configured"
            )
        embedding_client.set_embedding_model(
            model_id=settings.EMBEDDING_MODEL_ID,
            embedding_size=settings.EMBEDDING_MODEL_SIZE,
        )
        app.state.embedding_client = embedding_client

        vectordb_client = vectordb_provider_factory.create(
            provider=settings.VECTOR_DB_BACKEND
        )
        if vectordb_client is None:
            raise RuntimeError(
                f"Could not create vector database provider: {settings.VECTOR_DB_BACKEND}"
            )
        vectordb_client.connect()
        app.state.vectordb_client = vectordb_client

        app.state.template_parser = TemplateParser(
            language=settings.PRIMARY_LANG,
            default_language=settings.DEFAULT_LANG,
        )

        yield
    finally:
        try:
            if ragas_evaluator is not None:
                await ragas_evaluator.close()
        finally:
            mongo_conn.close()
            if vectordb_client is not None:
                vectordb_client.disconnect()


app = FastAPI(lifespan=lifespan)
setup_metrics(app)

app.include_router(base_router)
app.include_router(data.data)
app.include_router(nlp.nlp_router)

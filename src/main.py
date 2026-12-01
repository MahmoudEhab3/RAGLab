from fastapi import FastAPI
from routers import data, routes as base
from motor.motor_asyncio import AsyncIOMotorClient
from helpers.config import get_settings
from stores.llm.LLMProviderFactory import LLMProviderFactory

app = FastAPI()


@app.on_event("startup")
async def startup_db_client():
    settings = get_settings()
    app.state.mongo_conn = AsyncIOMotorClient(settings.mongo_url)
    app.state.db_client = app.state.mongo_conn[settings.mongo_db_name]

    llm_provider_factory = LLMProviderFactory(settings)

    generation_model_id = settings.GENERATION_MODEL_ID
    embedding_model_id = settings.EMBEDDING_MODEL_ID
    embedding_model_size = settings.EMBEDDING_MODEL_SIZE

    # generation client
    app.state.generation_client = llm_provider_factory.create(provider=settings.GENERATION_BACKEND)
    if app.state.generation_client is not None and generation_model_id is not None:
        app.state.generation_client.set_generation_model(model_id=generation_model_id)

    # embedding client
    app.state.embedding_client = llm_provider_factory.create(provider=settings.EMBEDDING_BACKEND)
    if (
        app.state.embedding_client is not None
        and embedding_model_id is not None
        and embedding_model_size is not None
    ):
        app.state.embedding_client.set_embedding_model(
            model_id=embedding_model_id,
            embedding_size=embedding_model_size,
        )


@app.on_event("shutdown")
async def shutdown_db_client():
    if hasattr(app.state, "mongo_conn"):
        app.state.mongo_conn.close()


app.include_router(base.router)
app.include_router(data.data)

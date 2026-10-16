from contextlib import asynccontextmanager
from fastapi import FastAPI
from motor.motor_asyncio import AsyncIOMotorClient

from helpers.config import settings
from routers.data import data
from routers.routes import router


# 1. Define the lifespan context manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic: Establish the database connection
    app.state.mongo_conn = AsyncIOMotorClient(settings.mongo_url)
    app.state.db_client = app.state.mongo_conn[settings.mongo_db_name]

    yield  # Application serves requests here

    # Shutdown logic: Close the MongoDB client connection cleanly
    app.state.mongo_conn.close()


# 2. Pass lifespan to FastAPI initialization
app = FastAPI(lifespan=lifespan)

# 3. Include your routers as normal
app.include_router(router)
app.include_router(data)

from fastapi import FastAPI
from raglab.routers.routes import router

app = FastAPI()

app.include_router(router)
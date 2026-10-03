from fastapi import FastAPI
from routers.routes import router
from routers.data import data


app = FastAPI()

app.include_router(router)
app.include_router(data)
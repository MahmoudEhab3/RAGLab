from fastapi import APIRouter
from raglab.config import settings

router = APIRouter(prefix="/api", tags=["general"])

@router.get("/")
def welcome():
    return settings.app_name, settings.version, settings.app_env
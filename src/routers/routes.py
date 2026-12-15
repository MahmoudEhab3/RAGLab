from fastapi import APIRouter,Depends,status
from helpers.config import get_settings,Settings
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/api", tags=["general"])

@router.get("/")
async def welcome(settings: Settings = Depends(get_settings)):
    return {
        "app_name": settings.app_name,
        "version": settings.version,
        "app_env": settings.app_env,
    }
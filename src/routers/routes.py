from fastapi import APIRouter, Depends

from helpers.config import Settings, get_settings

router = APIRouter(prefix="/api", tags=["general"])


@router.get("/")
async def welcome(settings: Settings = Depends(get_settings)):  # noqa: B008
    return {
        "app_name": settings.app_name,
        "version": settings.version,
        "app_env": settings.app_env,
    }

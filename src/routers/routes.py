from fastapi import APIRouter,Depends,status
from config import get_settings,Settings
from fastapi.responses import JSONResponse

router = APIRouter(prefix="/api", tags=["general"])

@router.get("/")
async def welcome(settings : Settings = Depends(get_settings)):
    return settings.app_name, settings.version, settings.app_env
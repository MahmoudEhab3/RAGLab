from fastapi import APIRouter,Depends,UploadFile,status
from fastapi.responses import JSONResponse
from config import get_settings,Settings
from controllers import DataController , ProjectController

data = APIRouter(prefix="/api", tags=["Data"])

@data.post("/upload/{fileId}")
async def upload(fileId : str,file : UploadFile,settings : Settings = Depends(get_settings)):

    validate , Signal = DataController().ValidateFile(file)

    if not validate:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"message": Signal})

    try:
        file_path = await ProjectController().save_file(file, fileId)
    except Exception as e:
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content={"message": str(e)})

    return JSONResponse(status_code=status.HTTP_200_OK, content={"message": Signal})

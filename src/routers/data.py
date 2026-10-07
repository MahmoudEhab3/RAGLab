from fastapi import APIRouter,Depends,UploadFile,status
from fastapi.responses import JSONResponse
from config import get_settings,Settings,settings
from controllers import DataController , ProjectController, ProcessController
import aiofiles
from models.enums import ResponseSignal
import logging
from .schemes.data import ProcessRequest

logger = logging.getLogger('uvicorn.error')

data = APIRouter(prefix="/api", tags=["Data"])

@data.post("/upload/{project_id}")
async def upload(project_id : str,file : UploadFile):

    validate , Signal = DataController().validate_uploaded_file(file)

    if not validate:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"message": Signal})

    if file.filename is None or file.filename == "":
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"message": "File name is required."})
    
    project_dir_path = ProjectController().get_project_path(project_id=project_id)
    file_path, file_id = DataController().generate_unique_filepath(
        orig_file_name=file.filename,
        project_id=project_id
    )

    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(settings.file_default_chunk_size):
                await f.write(chunk)
    except Exception as e:

        logger.error(f"Error while uploading file: {e}")

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.FILE_UPLOAD_FAILED.value
            }
        )

    return JSONResponse(
            content={
                "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
                "file_id": file_id
            }
        )

@data.post("/process/{project_id}")
async def process(project_id : str,request : ProcessRequest):
    content  = ProcessController(project_id=project_id).get_file_content(file_id = request.file_id)
    if content is None:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.FILE_VALIDATION_FAILED.value,
                "message": "Failed to load file content."
            }
        )
    
    chunks = ProcessController(project_id=project_id).process_file_content(
        file_content=content,
        file_id=request.file_id
    )

    return chunks
import logging
import os

import aiofiles
from fastapi import APIRouter, Request, UploadFile, status
from fastapi.responses import JSONResponse

from controllers import DataController, ProcessController
from helpers.config import settings
from models import AssetModel, ChunkModel, ProjectModel
from models.db_schemes import Asset, DataChunk
from models.enums import AssetTypeEnum, ResponseSignal

from .schemes.data import ProcessRequest

logger = logging.getLogger("uvicorn.error")

data = APIRouter(prefix="/api", tags=["Data"])


@data.post("/upload/{project_id}")
async def upload(request: Request, project_id: str, file: UploadFile):

    project_model = await ProjectModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    validate, signal = DataController().validate_uploaded_file(file)

    if not validate:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST, content={"message": signal}
        )

    if file.filename is None or file.filename == "":
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"message": "File name is required."},
        )

    if project.id is None:
        logger.error("Project record has no database ID for project %s", project_id)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"signal": ResponseSignal.HTTP_500_INTERNAL_SERVER_ERROR.value},
        )

    file_path, file_id = DataController().generate_unique_filepath(
        orig_file_name=file.filename, project_id=project_id
    )

    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(settings.file_default_chunk_size):
                await f.write(chunk)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error while uploading file: {e}")

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"signal": ResponseSignal.FILE_UPLOAD_FAILED.value},
        )

    # store the assets into the database
    asset_model = await AssetModel.create_instance(
        db_client=request.app.state.db_client
    )

    asset_resource = Asset(
        asset_project_id=project.id,
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=os.path.getsize(file_path),
    )

    await asset_model.create_asset(asset=asset_resource)

    return JSONResponse(
        content={
            "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
            "file_id": file_id,
        }
    )


@data.post("/process/{project_id}")
async def process_endpoint(
    request: Request, project_id: str, process_request: ProcessRequest
):

    chunk_size = (
        process_request.chunk_size if process_request.chunk_size is not None else 100
    )
    overlap_size = (
        process_request.overlap_size if process_request.overlap_size is not None else 20
    )
    do_reset = process_request.do_reset

    project_model = await ProjectModel.create_instance(
        db_client=request.app.state.db_client
    )

    project = await project_model.get_project_or_create_one(project_id=project_id)

    if project.id is None:
        logger.error("Project record has no database ID for project %s", project_id)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"signal": ResponseSignal.HTTP_500_INTERNAL_SERVER_ERROR.value},
        )

    asset_model = await AssetModel.create_instance(
        db_client=request.app.state.db_client
    )

    project_files_ids = {}
    if process_request.file_id:
        asset_record = await asset_model.get_asset_record(
            asset_project_id=project.id,
            asset_name=process_request.file_id,
            asset_type=AssetTypeEnum.FILE.value,
        )

        if asset_record is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "signal": ResponseSignal.FILE_ID_ERROR.value,
                },
            )

        project_files_ids = {asset_record.id: asset_record.asset_name}

    else:
        project_files = await asset_model.get_all_project_assets(
            asset_project_id=project.id,
            asset_type=AssetTypeEnum.FILE.value,
        )

        project_files_ids = {record.id: record.asset_name for record in project_files}

    if len(project_files_ids) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.NO_FILES_ERROR.value,
            },
        )

    process_controller = ProcessController(
        project_id=project_id,
        embedding_client=request.app.state.embedding_client,
    )

    no_records = 0
    no_files = 0

    chunk_model = await ChunkModel.create_instance(
        db_client=request.app.state.db_client
    )

    if do_reset:
        _ = await chunk_model.delete_chunks_by_project_id(project_id=project.id)

    for asset_id, file_id in project_files_ids.items():
        file_content = process_controller.get_file_content(file_id=file_id)

        if file_content is None:
            logger.error(f"Error while processing file: {file_id}")
            continue

        file_chunks = process_controller.process_file_content(
            file_content=file_content,
            file_id=file_id,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            chunking_strategy=process_request.chunking_strategy,
        )

        if file_chunks is None or len(file_chunks) == 0:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"signal": ResponseSignal.PROCESSING_FAILED.value},
            )

        file_chunks_records = []
        for i, chunk in enumerate(file_chunks, start=1):
            if chunk.page_content is None or chunk.metadata is None:
                logger.warning(
                    "Skipping invalid chunk for file %s at index %s",
                    file_id,
                    i,
                )
                continue

            file_chunks_records.append(
                DataChunk(
                    chunks=chunk.page_content,
                    chunk_metadata=chunk.metadata,
                    chunk_order=i,
                    chunk_project_id=project.id,
                    chunk_asset_id=asset_id,
                )
            )

        if not file_chunks_records:
            logger.error("No valid chunks were generated for file %s", file_id)
            continue

        no_records += await chunk_model.insert_many_chunks(chunks=file_chunks_records)
        no_files += 1

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": no_records,
            "processed_files": no_files,
        }
    )

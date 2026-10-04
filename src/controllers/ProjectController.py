from pathlib import Path
from fastapi import UploadFile


class ProjectController:

    async def save_file(self, file: UploadFile, file_id: str) -> str | None:

        upload_dir = Path("assets/files")
        upload_dir.mkdir(parents=True, exist_ok=True)

        if file.filename is None:
            return "File name is missing"

        extension = Path(file.filename).suffix
        file_path = upload_dir / f"{file_id}{extension}"

        with file_path.open("wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                buffer.write(chunk)

        return str(file_path)
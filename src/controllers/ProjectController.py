from pathlib import Path
from .BaseController import BaseController
from fastapi import UploadFile
import os

class ProjectController(BaseController):

    def get_project_path(self, project_id: str):

        dir = Path("assets/files")

        project_dir = os.path.join(
            dir,
            project_id
        )
        if not os.path.exists(project_dir):
            os.makedirs(project_dir)

        return project_dir

    
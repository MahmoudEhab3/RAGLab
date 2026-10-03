from controllers.BaseController import BaseController
from fastapi import UploadFile
from config import settings
from models import ResponseSignal

class DataController():

    def ValidateFile(self, file: UploadFile):
        if file.content_type not in settings.file_allowed_types:
            return False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED.value

        if file.size is not None and file.size > settings.file_max_size * 1024 * 1024:
            return False, ResponseSignal.FILE_SIZE_EXCEEDED.value

        return True, ResponseSignal.FILE_UPLOAD_SUCCESS.value
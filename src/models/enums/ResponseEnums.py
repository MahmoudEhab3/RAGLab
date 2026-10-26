from enum import Enum

class ResponseSignal(Enum):
    """Enum for different types of responses."""
    FILE_TYPE_NOT_SUPPORTED = "File type not supported"
    FILE_VALIDATION_FAILED = "File validation failed"
    FILE_VALIDATION_SUCCESS = "File validation success"
    FILE_SIZE_EXCEEDED = "File size exceeded"
    FILE_UPLOAD_SUCCESS = "File upload success"
    FILE_UPLOAD_FAILED = "File upload failed"
    FILE_ID_ERROR = "File ID error"
    NO_FILES_ERROR = "No files found"
    PROCESSING_SUCCESS = "Processing success"
    PROCESSING_FAILED = "Processing failed"
    HTTP_500_INTERNAL_SERVER_ERROR = "Internal server error"
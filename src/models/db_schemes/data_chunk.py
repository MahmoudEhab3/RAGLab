
from typing import ClassVar

from bson.objectid import ObjectId
from pydantic import BaseModel, Field


class DataChunk(BaseModel):
    id : ObjectId | None = Field(default=None, alias="_id")
    chunks : str = Field(..., min_length=1)
    chunk_metadata : dict 
    chunk_order : int = Field(..., gt=0)
    chunk_project_id : ObjectId
    chunk_asset_id : ObjectId | None = None

    class Config:
        arbitrary_types_allowed = True
        json_encoders: ClassVar = {
            ObjectId: str
        }

    @classmethod
    def get_indexes(cls):
        return [
            {
            "key"   : [("chunk_project_id", 1)],
            "name"  : "chunk_project_id_index_1",
            "unique": False
            }
        ]

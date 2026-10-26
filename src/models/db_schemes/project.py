import re

from pydantic import BaseModel, Field, field_validator
from typing import Optional
from bson.objectid import ObjectId

class Project(BaseModel):
    id: Optional[ObjectId] = Field(None, alias="_id")
    project_id: str = Field(..., min_length=1)

    @field_validator('project_id')
    def validate_project_id(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9._-]+", value):
            raise ValueError('project_id must contain only letters, numbers, dots, underscores, and dashes')
        return value

    class Config:
        arbitrary_types_allowed = True
        json_encoders = {
            ObjectId: str
        }

    @classmethod
    def get_indexes(cls):
        return[
            {
                "key"   : [("project_id", 1)],
                "name"  : "project_id_index_1",
                "unique" :True
            }
        ]

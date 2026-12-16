from datetime import UTC, datetime
from typing import ClassVar

from bson.objectid import ObjectId
from pydantic import BaseModel, Field


class Asset(BaseModel):
    id: ObjectId | None = Field(default=None, alias="_id")
    asset_project_id: ObjectId
    asset_type: str = Field(..., min_length=1)
    asset_name: str = Field(..., min_length=1)
    asset_size: int | None = Field(ge=0, default=None)
    asset_config: dict | None = Field(default=None)
    asset_pushed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    
    class Config:
        arbitrary_types_allowed = True
        json_encoders: ClassVar = {
            ObjectId: str
        }

    @classmethod
    def get_indexes(cls):

        return [
            {
                "key": [
                    ("asset_project_id", 1)
                ],
                "name": "asset_project_id_index_1",
                "unique": False
            },
            {
                "key": [
                    ("asset_project_id", 1),
                    ("asset_name", 1)
                ],
                "name": "asset_project_id_name_index_1",
                "unique": True
            },
        ]
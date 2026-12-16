from bson import ObjectId

from .BaseDataModel import BaseDataModel
from .db_schemes import Asset
from .enums.DataBaseEnum import DataBaseEnum


class AssetModel(BaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client=db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_ASSET_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        indexes = Asset.get_indexes()
        for index in indexes:
            await self.collection.create_index(
                index["key"], name=index["name"], unique=index["unique"]
            )

    async def create_asset(self, asset: Asset):
        result = await self.collection.insert_one(
            asset.model_dump(by_alias=True, exclude_unset=True)
        )
        asset.id = result.inserted_id

        return result.inserted_id

    async def get_all_project_assets(
        self, asset_project_id: str | ObjectId, asset_type: str
    ):

        records = await self.collection.find(
            {
                "asset_project_id": ObjectId(asset_project_id)
                if isinstance(asset_project_id, str)
                else asset_project_id,
                "asset_type": asset_type,
            }
        ).to_list(length=None)

        return [Asset(**record) for record in records]

    async def get_asset_record(
        self, asset_project_id: str | ObjectId, asset_name: str, asset_type: str
    ):

        record = await self.collection.find_one(
            {
                "asset_project_id": ObjectId(asset_project_id)
                if isinstance(asset_project_id, str)
                else asset_project_id,
                "asset_name": asset_name,
                "asset_type": asset_type,
            }
        )

        if record:
            return Asset(**record)

        return None

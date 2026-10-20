from .BaseDataModel import BaseDataModel
from .db_schemes import DataChunk
from .enums.DataBaseEnum import DataBaseEnum
from bson import ObjectId
from pymongo import InsertOne

class ChunkModel(BaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client = db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_CHUNKS_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        indexes = DataChunk.get_indexes()
        for index in indexes:
            await self.collection.create_index(
                index["key"],
                name=index["name"],
                unique=index["unique"]
            )

    async def create_chunk(self,chunk : DataChunk ):
            result = await self.collection.insert_one(
            chunk.model_dump(by_alias=True, exclude_none=True)
        )
            chunk.id = result.inserted_id
            return chunk
    
    async def get_chunk(self, chunk_id: str):
    
            record = await self.collection.find_one({
                "id": ObjectId(chunk_id)
            })
    
            if record is None:
                return None
            
            return DataChunk(**record)

    async def delete_chunks_by_project_id(self, project_id: ObjectId):
        result = await self.collection.delete_many({
            "chunk_project_id": project_id
        })
        return result.deleted_count

    async def insert_many_chunks(self, chunk: list[DataChunk], batch_size: int = 100):
        inserted_count = 0
        for i in range(0, len(chunk), batch_size):
            batch = chunk[i:i + batch_size]
            requests = [
                InsertOne(c.model_dump(by_alias=True, exclude_none=True))
                for c in batch
            ]
            result = await self.collection.bulk_write(requests)
            inserted_count += result.inserted_count
        return inserted_count

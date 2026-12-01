from qdrant_client import models, QdrantClient
from ..vectorDBInterface import VectorDBInterface
from ..vectorDBEnums import DistanceMethodEnums
import logging
from typing import Any, List
from uuid import uuid4

class QdrantDBProvider(VectorDBInterface):

    def __init__(self, db_path: str, distance_method: str):

        self.client: QdrantClient | None = None
        self.db_path = db_path

        if distance_method == DistanceMethodEnums.COSINE.value:
            self.distance_method = models.Distance.COSINE
        elif distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = models.Distance.DOT
        else:
            raise ValueError(f"Unsupported Qdrant distance method: {distance_method}")

        self.logger = logging.getLogger(__name__)

    def _get_client(self) -> QdrantClient:
        if self.client is None:
            raise RuntimeError("Qdrant client is not connected")
        return self.client

    def connect(self):
        self.client = QdrantClient(path=self.db_path)

    def disconnect(self):
        if self.client is not None:
            self.client.close()
        self.client = None

    def is_collection_existed(self, collection_name: str) -> bool:
        return self._get_client().collection_exists(collection_name=collection_name)
    
    def list_all_collections(self) -> List:
        return self._get_client().get_collections().collections
    
    def get_collection_info(self, collection_name: str) -> dict[str, Any]:
        return self._get_client().get_collection(
            collection_name=collection_name
        ).model_dump()
    
    def delete_collection(self, collection_name: str):
        if self.is_collection_existed(collection_name):
            return self._get_client().delete_collection(collection_name=collection_name)
        
    def create_collection(self, collection_name: str, 
                                embedding_size: int,
                                do_reset: bool = False):
        if do_reset:
            _ = self.delete_collection(collection_name=collection_name)
        
        if not self.is_collection_existed(collection_name):
            _ = self._get_client().create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,
                    distance=self.distance_method
                )
            )

            return True
        
        return False
    
    def insert_one(self, collection_name: str, text: str, vector: list,
                         metadata: dict | None = None, 
                         record_id: str | None = None):
        
        if not self.is_collection_existed(collection_name):
            self.logger.error(f"Can not insert new record to non-existed collection: {collection_name}")
            return False
        
        try:
            self._get_client().upload_points(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=record_id or str(uuid4()),
                        vector=vector,
                        payload={
                            "text": text, "metadata": metadata
                        }
                    )
                ],
                wait=True,
            )
        except Exception as e:
            self.logger.error(f"Error while inserting batch: {e}")
            return False

        return True
    
    def insert_many(self, collection_name: str, texts: list, 
                          vectors: list, metadata: list | None = None, 
                          record_ids: list | None = None, batch_size: int = 50):

        if len(vectors) != len(texts):
            raise ValueError("texts and vectors must have the same length")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")
        
        if metadata is None:
            metadata = [None] * len(texts)
        elif len(metadata) != len(texts):
            raise ValueError("metadata must have the same length as texts")

        if record_ids is None:
            record_ids = [None] * len(texts)
        elif len(record_ids) != len(texts):
            raise ValueError("record_ids must have the same length as texts")

        for i in range(0, len(texts), batch_size):
            batch_end = i + batch_size

            batch_texts = texts[i:batch_end]
            batch_vectors = vectors[i:batch_end]
            batch_metadata = metadata[i:batch_end]
            batch_record_ids = record_ids[i:batch_end]

            batch_records = [
                models.PointStruct(
                    id=batch_record_ids[x] or str(uuid4()),
                    vector=batch_vectors[x],
                    payload={
                        "text": batch_texts[x], "metadata": batch_metadata[x]
                    }
                )

                for x in range(len(batch_texts))
            ]

            try:
                self._get_client().upload_points(
                    collection_name=collection_name,
                    points=batch_records,
                    wait=True,
                )
            except Exception as e:
                self.logger.error(f"Error while inserting batch: {e}")
                return False

        return True
        
    def search_by_vector(self, collection_name: str, vector: list, limit: int = 5):

        return self._get_client().query_points(
            collection_name=collection_name,
            query=vector,
            limit=limit
        ).points

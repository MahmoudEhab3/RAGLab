import logging
from typing import Any
from uuid import UUID, uuid4

from qdrant_client import QdrantClient, models

from models.db_schemes import RetrievedDocument

from ..vectorDBEnums import DistanceMethodEnums
from ..vectorDBInterface import VectorDBInterface

TEXT_INDEX_FIELD = "text"


class QdrantDBProvider(VectorDBInterface):
    def __init__(self, db_path: str, distance_method: str):
        self.client: QdrantClient | None = None
        self.db_path = db_path
        distance_methods = {
            DistanceMethodEnums.COSINE.value: models.Distance.COSINE,
            DistanceMethodEnums.DOT.value: models.Distance.DOT,
            DistanceMethodEnums.EUCLID.value: models.Distance.EUCLID,
            "euclidean": models.Distance.EUCLID,
            DistanceMethodEnums.MANHATTAN.value: models.Distance.MANHATTAN,
        }
        try:
            self.distance_method = distance_methods[distance_method.casefold()]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported Qdrant distance method: {distance_method}"
            ) from exc
        self.logger = logging.getLogger(__name__)

    def _get_client(self) -> QdrantClient:
        if self.client is None:
            raise RuntimeError("Qdrant client is not connected")
        return self.client

    def connect(self):
        if self.db_path.startswith(("http://", "https://")):
            self.client = QdrantClient(url=self.db_path)
        else:
            self.client = QdrantClient(path=self.db_path)

    def disconnect(self):
        if self.client is not None:
            self.client.close()
        self.client = None

    def is_collection_existed(self, collection_name: str) -> bool:
        return self._get_client().collection_exists(collection_name=collection_name)

    def list_all_collections(self) -> list:
        return self._get_client().get_collections().collections

    def get_collection_info(self, collection_name: str) -> dict[str, Any] | None:
        if not self.is_collection_existed(collection_name):
            return None
        return (
            self._get_client()
            .get_collection(collection_name=collection_name)
            .model_dump()
        )

    def delete_collection(self, collection_name: str):
        if self.is_collection_existed(collection_name):
            return self._get_client().delete_collection(collection_name=collection_name)

    def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ):
        if do_reset:
            _ = self.delete_collection(collection_name=collection_name)

        created = not self.is_collection_existed(collection_name)
        if created:
            _ = self._get_client().create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size, distance=self.distance_method
                ),
            )

        self._ensure_text_index(collection_name)

        return created

    def _ensure_text_index(self, collection_name: str):
        self._get_client().create_payload_index(
            collection_name=collection_name,
            field_name=TEXT_INDEX_FIELD,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                scoring=True,
            ),
            wait=True,
        )

    def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list[float],
        metadata: dict | None = None,
        record_id: int | str | UUID | None = None,
    ):
        if not self.is_collection_existed(collection_name):
            self.logger.error(
                f"Can not insert new record to non-existed collection: {collection_name}"
            )
            return False

        try:
            self._get_client().upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=record_id if record_id is not None else str(uuid4()),
                        vector=vector,
                        payload={"text": text, "metadata": metadata},
                    )
                ],
                wait=True,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error(f"Error while inserting batch: {e}")
            return False

        return True

    def insert_many(
        self,
        collection_name: str,
        texts: list[str],
        vectors: list[list[float]],
        metadata: list[dict | None] | None = None,
        record_ids: list[int | str | UUID] | None = None,
        batch_size: int = 50,
    ):
        if len(texts) != len(vectors):
            raise ValueError("texts and vectors must have the same length")
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        metadata_values = metadata if metadata is not None else [None] * len(texts)
        if len(metadata_values) != len(texts):
            raise ValueError("metadata must have the same length as texts")

        point_ids = (
            record_ids if record_ids is not None else [str(uuid4()) for _ in texts]
        )
        if len(point_ids) != len(texts):
            raise ValueError("record_ids must have the same length as texts")

        for i in range(0, len(texts), batch_size):
            batch_end = i + batch_size

            batch_texts = texts[i:batch_end]
            batch_vectors = vectors[i:batch_end]
            batch_metadata = metadata_values[i:batch_end]
            batch_record_ids = point_ids[i:batch_end]

            batch_points = [
                models.PointStruct(
                    id=batch_record_ids[x],
                    vector=batch_vectors[x],
                    payload={"text": batch_texts[x], "metadata": batch_metadata[x]},
                )
                for x in range(len(batch_texts))
            ]

            try:
                self._get_client().upsert(
                    collection_name=collection_name,
                    points=batch_points,
                    wait=True,
                )
            except Exception as e:  # noqa: BLE001
                self.logger.error(f"Error while inserting batch: {e}")
                return False

        return True

    def search_by_vector(
        self, collection_name: str, vector: list[float], limit: int = 5
    ) -> list[RetrievedDocument]:
        if not self.is_collection_existed(collection_name):
            return []
        results = (
            self._get_client()
            .query_points(
                collection_name=collection_name,
                query=vector,
                limit=limit,
                with_payload=True,
            )
            .points
        )
        return self._to_retrieved_documents(results)

    def search_by_text(
        self, collection_name: str, text: str, limit: int = 5
    ) -> list[RetrievedDocument]:
        if not self.is_collection_existed(collection_name):
            return []

        self._ensure_text_index(collection_name)
        results = (
            self._get_client()
            .query_points(
                collection_name=collection_name,
                query=models.TextQuery(text=text),
                using=TEXT_INDEX_FIELD,
                limit=limit,
                with_payload=True,
            )
            .points
        )
        return self._to_retrieved_documents(results)

    def search_hybrid(
        self,
        collection_name: str,
        text: str,
        vector: list[float],
        limit: int = 5,
    ) -> list[RetrievedDocument]:
        if not self.is_collection_existed(collection_name):
            return []

        self._ensure_text_index(collection_name)
        results = (
            self._get_client()
            .query_points(
                collection_name=collection_name,
                prefetch=[
                    models.Prefetch(query=vector, limit=limit),
                    models.Prefetch(
                        query=models.TextQuery(text=text),
                        using=TEXT_INDEX_FIELD,
                        limit=limit,
                    ),
                ],
                query=models.RrfQuery(rrf=models.Rrf()),
                limit=limit,
                with_payload=True,
            )
            .points
        )
        return self._to_retrieved_documents(results)

    @staticmethod
    def _to_retrieved_documents(results) -> list[RetrievedDocument]:
        documents = []
        for result in results:
            payload = result.payload
            if payload is None or not isinstance(payload.get("text"), str):
                raise ValueError("Qdrant result is missing its text payload")
            documents.append(
                RetrievedDocument(score=result.score, text=payload["text"])
            )
        return documents

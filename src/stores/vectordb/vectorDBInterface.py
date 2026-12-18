from abc import ABC, abstractmethod


class VectorDBInterface(ABC):
    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def disconnect(self):
        pass

    @abstractmethod
    def is_collection_existed(self, collection_name: str) -> bool:
        pass

    @abstractmethod
    def list_all_collections(self) -> list:
        pass

    @abstractmethod
    def get_collection_info(self, collection_name: str) -> dict | None:
        pass

    @abstractmethod
    def delete_collection(self, collection_name: str) -> bool | None:
        pass

    @abstractmethod
    def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ) -> bool | None:
        pass

    @abstractmethod
    def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict | None = None,
        record_id: str | None = None,
    ) -> bool | None:
        pass

    @abstractmethod
    def insert_many(
        self,
        collection_name: str,
        texts: list,
        vectors: list,
        metadata: list | None = None,
        record_ids: list | None = None,
        batch_size: int = 50,
    ) -> bool | None:
        pass

    @abstractmethod
    def search_by_vector(self, collection_name: str, vector: list, limit: int) -> list:
        pass

    @abstractmethod
    def search_by_text(self, collection_name: str, text: str, limit: int) -> list:
        pass

    @abstractmethod
    def search_hybrid(
        self, collection_name: str, text: str, vector: list, limit: int
    ) -> list:
        pass

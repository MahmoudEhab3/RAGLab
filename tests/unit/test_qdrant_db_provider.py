import pytest
from qdrant_client import QdrantClient, models

from src.stores.vectordb.providers.QdrantDBProvider import QdrantDBProvider


@pytest.mark.parametrize(
    ("distance_method", "expected_distance"),
    [
        ("COSINE", models.Distance.COSINE),
        ("dot", models.Distance.DOT),
        ("euclid", models.Distance.EUCLID),
        ("euclidean", models.Distance.EUCLID),
        ("MANHATTAN", models.Distance.MANHATTAN),
    ],
)
def test_qdrant_provider_accepts_supported_distance_methods(
    distance_method, expected_distance
):
    provider = QdrantDBProvider(db_path=":memory:", distance_method=distance_method)

    assert provider.distance_method == expected_distance


def test_qdrant_provider_rejects_unsupported_distance_method():
    with pytest.raises(ValueError, match="Unsupported Qdrant distance method"):
        QdrantDBProvider(db_path=":memory:", distance_method="unsupported")


def test_native_bm25_and_rrf_hybrid_search():
    provider = QdrantDBProvider(db_path=":memory:", distance_method="cosine")
    provider.client = QdrantClient(":memory:")

    try:
        assert provider.create_collection("test", embedding_size=2)
        assert provider.insert_many(
            collection_name="test",
            texts=["solar eclipse rareterm", "baseball game", "cooking recipe"],
            vectors=[[0.0, 1.0], [1.0, 0.0], [0.8, 0.2]],
        )

        bm25_results = provider.search_by_text(
            collection_name="test", text="rareterm", limit=3
        )
        hybrid_results = provider.search_hybrid(
            collection_name="test",
            text="rareterm",
            vector=[1.0, 0.0],
            limit=3,
        )

        assert [result.text for result in bm25_results] == [
            "solar eclipse rareterm"
        ]
        assert hybrid_results[0].text == "solar eclipse rareterm"
    finally:
        provider.disconnect()


def test_bm25_search_indexes_payloads_in_an_existing_collection():
    client = QdrantClient(":memory:")
    client.create_collection(
        "existing",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
    )
    client.upsert(
        "existing",
        [
            models.PointStruct(
                id=1,
                vector=[1.0, 0.0],
                payload={"text": "existing searchable text"},
            )
        ],
    )

    provider = QdrantDBProvider(db_path=":memory:", distance_method="cosine")
    provider.client = client

    try:
        results = provider.search_by_text(
            collection_name="existing", text="searchable", limit=1
        )

        assert [result.text for result in results] == ["existing searchable text"]
    finally:
        provider.disconnect()

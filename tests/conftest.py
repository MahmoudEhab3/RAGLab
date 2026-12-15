import os

os.environ.setdefault("VECTOR_DB_PATH", "./test_db")
os.environ.setdefault("VECTOR_DB_DISTANCE_METHOD", "Cosine")
os.environ.setdefault("VECTOR_DB_BACKEND", "QDRANT")

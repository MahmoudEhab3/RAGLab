from enum import Enum


class VectorDBEnums(Enum):
    QDRANT = "QDRANT"


class DistanceMethodEnums(Enum):
    COSINE = "cosine"
    DOT = "dot"
    EUCLID = "euclid"
    MANHATTAN = "manhattan"


class SearchModeEnum(Enum):
    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"

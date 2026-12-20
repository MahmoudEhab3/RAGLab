from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "RagLab"
    version: str = "0.1.0"
    llm_api_key: str = ""
    app_env: str = "development"
    file_allowed_types: list[str] = ["text/plain", "application/pdf"]
    file_max_size: int = 10
    file_default_chunk_size: int = 512000
    mongo_url: str = "mongodb://localhost:27017"
    mongo_db_name: str = "mini-rag"
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    GENERATION_BACKEND: str = "OPENAI"
    EMBEDDING_BACKEND: str = "COHERE"
    OPENAI_API_KEY: str | None = None
    OPENAI_API_URL: str | None = None
    COHERE_API_KEY: str | None = None
    OPENROUTER_API_KEY: str | None = None
    RERANKING_BACKEND: str | None = None
    RERANKING_MODEL_ID: str | None = None
    RERANKING_CANDIDATE_LIMIT: int = 20
    QUERY_REWRITER_BACKEND: str | None = None
    QUERY_REWRITER_MODEL_ID: str | None = None
    RAGAS_BACKEND: str | None = None
    RAGAS_API_KEY: str | None = None
    RAGAS_API_URL: str | None = None
    RAGAS_MODEL_ID: str | None = None
    GENERATION_MODEL_ID: str | None = None
    EMBEDDING_MODEL_ID: str | None = None
    EMBEDDING_MODEL_SIZE: int | None = None
    INPUT_DEFAULT_MAX_CHARACTERS: int | None = None
    GENERATION_DEFAULT_MAX_TOKENS: int | None = None
    GENERATION_DEFAULT_TEMPERATURE: float | None = None
    VECTOR_DB_PATH: str
    VECTOR_DB_DISTANCE_METHOD: str
    VECTOR_DB_BACKEND: str
    PRIMARY_LANG: str = "en"
    DEFAULT_LANG: str = "en"


settings = Settings()  # type: ignore


def get_settings() -> Settings:
    return settings

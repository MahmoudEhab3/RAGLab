from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "RagLab"
    version: str = "0.1.0"
    llm_api_key: str = "your-llm-api-key"
    app_env: str = "development"
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()

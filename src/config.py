from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "RagLab"
    version: str = "0.1.0"
    llm_api_key: str = "your-llm-api-key"
    app_env: str = "development"
    file_allowed_types : list = ["text/plain","application/pdf"]
    file_max_size : int = 10
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()

def get_settings():
    settings = Settings()
    return settings

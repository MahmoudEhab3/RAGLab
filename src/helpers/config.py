from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str 
    version: str 
    llm_api_key: str 
    app_env: str 
    file_allowed_types : list
    file_max_size : int 
    file_default_chunk_size : int 
    mongo_url : str 
    mongo_db_name : str 
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings() # type: ignore


def get_settings() -> Settings:
    return settings

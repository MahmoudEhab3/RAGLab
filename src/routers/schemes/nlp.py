from pydantic import BaseModel

from stores.vectordb.vectorDBEnums import SearchModeEnum


class PushRequest(BaseModel):
    do_reset: bool = False


class SearchRequest(BaseModel):
    text: str
    limit: int = 5
    search_mode: SearchModeEnum = SearchModeEnum.VECTOR


class QueryRewriteRequest(BaseModel):
    text: str

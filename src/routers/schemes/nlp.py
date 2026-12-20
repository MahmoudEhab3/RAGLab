from typing import Literal

from pydantic import BaseModel, Field

from stores.vectordb.vectorDBEnums import SearchModeEnum


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class PushRequest(BaseModel):
    do_reset: bool = False


class SearchRequest(BaseModel):
    text: str
    limit: int = 5
    search_mode: SearchModeEnum = SearchModeEnum.VECTOR
    history: list[ConversationMessage] = Field(default_factory=list, max_length=50)
    rerank: bool = False
    rewrite: bool = False


class RerankRequest(SearchRequest):
    limit: int = Field(default=20, ge=1, le=50)


class QueryRewriteRequest(BaseModel):
    text: str
    history: list[ConversationMessage] = Field(default_factory=list, max_length=50)


class EvaluationCase(BaseModel):
    question: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    history: list[ConversationMessage] = Field(default_factory=list, max_length=50)


class EvaluationRequest(BaseModel):
    cases: list[EvaluationCase] = Field(min_length=1, max_length=50)
    limit: int = Field(default=5, ge=1, le=50)
    search_mode: SearchModeEnum = SearchModeEnum.VECTOR

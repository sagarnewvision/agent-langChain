from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    session_id: str = Field(default="default", min_length=1, max_length=200)


class ChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    tool_calls: list[dict] = []
    tool_results: list[dict] = []


class IngestionResponse(BaseModel):
    files_discovered: int
    files_ingested: int
    chunks_added: int
    errors: list[dict]
    documents: list[dict]
    completed_at: str

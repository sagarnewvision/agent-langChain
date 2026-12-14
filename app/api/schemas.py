from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    session_id: str = Field(default="default", min_length=1, max_length=200)


class ChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    tool_calls: list[dict] = Field(default_factory=list)
    tool_results: list[dict] = Field(default_factory=list)
    plan: list[dict] = Field(default_factory=list)
    retrieved_context: list[dict] = Field(default_factory=list)
    trace_id: str | None = None
    span_id: str | None = None


class IngestionResponse(BaseModel):
    files_discovered: int
    files_ingested: int
    chunks_added: int
    errors: list[dict]
    documents: list[dict]
    completed_at: str

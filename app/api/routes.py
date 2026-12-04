from fastapi import APIRouter, HTTPException

from app.api.schemas import ChatRequest, ChatResponse, IngestionResponse
from app.agent.agent_builder import run_agent
from app.ingestion.pipeline import ingest_directory

router = APIRouter(prefix="/api/v1", tags=["agent"])


@router.get("/health")
def health():
    return {"status": "ok", "service": "agent-evaluation"}


@router.post("/ingest", response_model=IngestionResponse)
def ingest():
    result = ingest_directory()
    if result["errors"] and result["files_ingested"] == 0:
        raise HTTPException(status_code=500, detail=result)
    return result


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        return run_agent(request.question, request.session_id)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {type(exc).__name__}: {exc}",
        )

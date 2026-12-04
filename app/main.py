from fastapi import FastAPI
from app.api.routes import router
from app.logging_config import configure_logging

configure_logging()

app = FastAPI(
    title="LangChain Agent Evaluation API",
    description="Provider-configurable agent with Chroma RAG and public API tools.",
    version="1.0.0",
)
app.include_router(router)


@app.get("/")
def root():
    return {
        "message": "LangChain Agent Evaluation API",
        "docs": "/docs",
        "health": "/api/v1/health",
    }

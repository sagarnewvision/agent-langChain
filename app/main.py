from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from app.config import OTEL_SERVICE_NAME
from app.logging_config import configure_logging
from app.telemetry import configure_telemetry

configure_logging()
configure_telemetry(OTEL_SERVICE_NAME)

from app.api.routes import router

app = FastAPI(
    title="LangChain Agent Evaluation API",
    description="Provider-configurable agent with Chroma RAG and public API tools.",
    version="1.0.0",
)
app.include_router(router)
FastAPIInstrumentor.instrument_app(app)


@app.get("/")
def root():
    return {
        "message": "LangChain Agent Evaluation API",
        "docs": "/docs",
        "health": "/api/v1/health",
    }

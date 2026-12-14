from pathlib import Path
import os
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def project_path(env_name: str, default: str) -> Path:
    value = Path(os.getenv(env_name, default))
    return value if value.is_absolute() else PROJECT_ROOT / value


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen3.5:4b")
OLLAMA_EMBEDDING_MODEL = os.getenv(
    "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest"
)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL",
    "https://learning-ai-newvision-resource.openai.azure.com/openai/v1",
)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna")
OPENAI_EMBEDDING_MODEL = os.getenv(
    "OPENAI_EMBEDDING_MODEL", "text-embedding-3-large"
)

RAW_DATA_DIR = project_path("RAW_DATA_DIR", "data/raw")
PROCESSED_DATA_DIR = project_path("PROCESSED_DATA_DIR", "data/processed")
CHROMA_PERSIST_DIR = project_path(
    "CHROMA_PERSIST_DIR", "data/vector_db/chroma_db"
)
INGESTION_LOG_DIR = PROJECT_ROOT / "data" / "ingestion_logs"
REPORT_DIR = PROJECT_ROOT / "reports"

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "company_knowledge")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))
RUN_LLM_TESTS = os.getenv("RUN_LLM_TESTS", "false").lower() == "true"
OTEL_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "agent-evaluation")
OTEL_EXPORTER_OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
OTEL_EXPORTER_OTLP_INSECURE = (
    os.getenv("OTEL_EXPORTER_OTLP_INSECURE", "true").lower() == "true"
)
OTEL_CAPTURE_CONTENT = (
    os.getenv("OTEL_CAPTURE_CONTENT", "true").lower() in {"1", "true", "yes", "on"}
)

for directory in (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, CHROMA_PERSIST_DIR,
    INGESTION_LOG_DIR, REPORT_DIR
):
    directory.mkdir(parents=True, exist_ok=True)

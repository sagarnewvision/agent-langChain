from app.ingestion.pipeline import ingest_directory
from app.logging_config import configure_logging

if __name__ == "__main__":
    configure_logging()
    summary = ingest_directory()
    print(summary)

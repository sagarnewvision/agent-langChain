import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, INGESTION_LOG_DIR
from app.ingestion.document_loader import discover_files, load_file
from app.ingestion.chunking import split_documents
from app.rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_directory(directory: Path = RAW_DATA_DIR) -> dict:
    """
    Ingest supported files. Existing chunks for the same document are
    deleted before the latest version is inserted, preventing stale duplicates.
    """
    vector_store = get_vector_store()
    files = discover_files(directory)
    summary = {
        "files_discovered": len(files),
        "files_ingested": 0,
        "chunks_added": 0,
        "errors": [],
        "documents": [],
    }

    all_chunk_records = []

    for path in files:
        try:
            file_hash = sha256_file(path)
            source_documents = load_file(path)
            chunks = split_documents(source_documents)

            if not chunks:
                logger.warning("No text extracted from %s", path.name)
                continue

            # Stable document ID and chunk IDs make re-ingestion repeatable.
            document_id = hashlib.sha256(
                f"{path.name}:{file_hash}".encode("utf-8")
            ).hexdigest()

            # Remove previous versions of this source before inserting current.
            vector_store.delete(where={"source": path.name})

            ids = []
            for index, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": path.name,
                    "document_id": document_id,
                    "chunk_index": index,
                    "file_hash": file_hash,
                })
                chunk_id = hashlib.sha256(
                    f"{document_id}:{index}".encode("utf-8")
                ).hexdigest()
                ids.append(chunk_id)
                all_chunk_records.append({
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "content": chunk.page_content,
                    "metadata": chunk.metadata,
                })

            vector_store.add_documents(chunks, ids=ids)

            summary["files_ingested"] += 1
            summary["chunks_added"] += len(chunks)
            summary["documents"].append({
                "source": path.name,
                "document_id": document_id,
                "chunks": len(chunks),
                "file_hash": file_hash,
            })
            logger.info("Ingested %s into %s chunks", path.name, len(chunks))

        except Exception as exc:
            logger.exception("Failed to ingest %s", path)
            summary["errors"].append({"file": path.name, "error": str(exc)})

    # Save an inspectable copy of chunks for debugging/audit.
    chunk_file = PROCESSED_DATA_DIR / "chunks.json"
    chunk_file.write_text(
        json.dumps(all_chunk_records, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    summary["completed_at"] = datetime.now(timezone.utc).isoformat()
    log_file = INGESTION_LOG_DIR / "latest_ingestion.json"
    log_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary

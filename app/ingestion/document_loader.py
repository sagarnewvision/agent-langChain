import csv
import json
from pathlib import Path
from typing import List

from docx2txt import process as extract_docx
from pypdf import PdfReader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".json", ".csv"}


def load_file(file_path: Path) -> List[Document]:
    """Load one supported file and return LangChain Documents with source metadata."""
    suffix = file_path.suffix.lower()
    source = file_path.name
    docs: List[Document] = []

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": source, "page": page_number,
                              "file_type": "pdf"}
                ))

    elif suffix == ".docx":
        text = extract_docx(str(file_path)) or ""
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": source, "page": 1,
                          "file_type": "docx"}
            ))

    elif suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8", errors="ignore")
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": source, "page": 1,
                          "file_type": suffix.lstrip(".")}
            ))

    elif suffix == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        text = json.dumps(raw, ensure_ascii=False, indent=2)
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": source, "page": 1,
                          "file_type": "json"}
            ))

    elif suffix == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
        text = "\n".join(" | ".join(row) for row in rows)
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": source, "page": 1,
                          "file_type": "csv"}
            ))

    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return docs


def discover_files(directory: Path) -> List[Path]:
    """Recursively discover supported files under the raw data directory."""
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

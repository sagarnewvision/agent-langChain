from app.ingestion.document_loader import load_file
from app.ingestion.chunking import split_documents
from langchain_core.documents import Document


def test_load_txt_file(temporary_text_file):
    docs = load_file(temporary_text_file)
    assert len(docs) == 1
    assert "contact HR" in docs[0].page_content
    assert docs[0].metadata["source"] == "employee_faq.txt"


def test_chunking_returns_documents():
    source = Document(page_content=("Company policy information. " * 300),
                      metadata={"source": "sample.txt"})
    chunks = split_documents([source])
    assert len(chunks) > 1
    assert all(chunk.page_content for chunk in chunks)

import pytest
from pathlib import Path
from langchain_core.documents import Document


@pytest.fixture
def sample_documents():
    return [
        Document(
            page_content="Employees receive annual leave according to company policy.",
            metadata={"source": "leave_policy.pdf", "page": 1},
        ),
        Document(
            page_content="The company handbook describes employee conduct.",
            metadata={"source": "company_handbook.pdf", "page": 2},
        ),
    ]


@pytest.fixture
def temporary_text_file(tmp_path: Path):
    path = tmp_path / "employee_faq.txt"
    path.write_text(
        "Employees can contact HR for benefits questions.",
        encoding="utf-8",
    )
    return path

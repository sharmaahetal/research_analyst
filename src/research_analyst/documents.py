from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class SourceDocument:
    text: str
    source_path: str
    source_type: str
    company: str
    year: int | None
    title: str


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def collect_documents(data_dir: Path) -> list[SourceDocument]:
    """Load 10-K and analyst-report documents from data directory."""
    tenk_dir = data_dir / "10k"
    reports_dir = data_dir / "analyst_reports"

    documents: list[SourceDocument] = []
    documents.extend(_read_documents_from_dir(tenk_dir, source_type="10k"))
    documents.extend(_read_documents_from_dir(reports_dir, source_type="analyst_report"))
    return documents


def chunk_documents(
    documents: Iterable[SourceDocument],
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap

    for doc in documents:
        cleaned_text = " ".join(doc.text.split())
        for start in range(0, len(cleaned_text), step):
            end = start + chunk_size
            window = cleaned_text[start:end].strip()
            if not window:
                continue

            chunk_id = f"{doc.source_type}:{doc.source_path}:{start}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=window,
                    metadata={
                        "source_path": doc.source_path,
                        "source_type": doc.source_type,
                        "company": doc.company,
                        "year": doc.year if doc.year is not None else -1,
                        "title": doc.title,
                    },
                )
            )
    return chunks


def _read_documents_from_dir(directory: Path, source_type: str) -> list[SourceDocument]:
    if not directory.exists():
        return []

    supported_paths = sorted(
        [*directory.glob("*.txt"), *directory.glob("*.md"), *directory.glob("*.pdf")]
    )
    return [_build_document(path, source_type=source_type) for path in supported_paths]


def _build_document(path: Path, source_type: str) -> SourceDocument:
    if path.suffix.lower() == ".pdf":
        text = _extract_pdf_text(path)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")

    company, year = _parse_company_and_year(path.stem)
    return SourceDocument(
        text=text,
        source_path=str(path),
        source_type=source_type,
        company=company,
        year=year,
        title=path.stem.replace("_", " ").replace("-", " "),
    )


def _extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _parse_company_and_year(file_stem: str) -> tuple[str, int | None]:
    """
    Parse filename patterns like:
    - apple_2024_10k
    - microsoft-2023-risk-report
    """
    parts = file_stem.replace("-", "_").split("_")
    year: int | None = None
    company_tokens: list[str] = []

    for part in parts:
        if len(part) == 4 and part.isdigit():
            year = int(part)
        else:
            company_tokens.append(part)

    company = company_tokens[0] if company_tokens else "unknown"
    return company.lower(), year

from pathlib import Path

from research_analyst.documents import chunk_documents, collect_documents


def test_collect_documents_reads_txt_files(tmp_path: Path) -> None:
    tenk_dir = tmp_path / "10k"
    tenk_dir.mkdir(parents=True)
    file_path = tenk_dir / "apple_2024_10k.txt"
    file_path.write_text("Risk factors include supply chain pressure.", encoding="utf-8")

    docs = collect_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].company == "apple"
    assert docs[0].year == 2024


def test_chunk_documents_builds_metadata() -> None:
    docs = collect_documents(Path("tests/fixtures/data"))
    chunks = chunk_documents(docs, chunk_size=60, chunk_overlap=10)

    assert len(chunks) > 0
    first = chunks[0]
    assert "source_type" in first.metadata
    assert "company" in first.metadata
    assert "year" in first.metadata

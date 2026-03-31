from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from research_analyst.config import get_settings
from research_analyst.documents import chunk_documents, collect_documents
from research_analyst.qa import ResearchQA
from research_analyst.vector_store import ResearchVectorStore

app = typer.Typer(help="LLM-powered research analyst over 10-Ks and analyst reports.")
console = Console()


@app.command()
def ingest(
    data_dir: Annotated[
        Path,
        typer.Option(help="Directory containing 10k/ and analyst_reports/"),
    ] = Path("data"),
) -> None:
    """Read source documents, chunk them, embed, and store in vector DB."""
    settings = get_settings()
    vector_store = ResearchVectorStore(settings)

    documents = collect_documents(data_dir)
    if not documents:
        console.print("[bold yellow]No documents found to ingest.[/bold yellow]")
        return

    chunks = chunk_documents(
        documents=documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    upserted_count = vector_store.upsert_chunks(chunks)
    console.print(f"[bold green]Ingestion complete.[/bold green] Upserted {upserted_count} chunks.")


@app.command()
def query(
    question: str = typer.Argument(..., help="Research question to answer"),
    company: str | None = typer.Option(
        None,
        help="Optional company filter, e.g. apple",
    ),
    top_k: int | None = typer.Option(None, help="Override retrieval top-k"),
    evidence_only: bool = typer.Option(
        False,
        "--evidence-only",
        help="Print retrieved chunks only (no chat model; works without Ollama/OpenAI).",
    ),
) -> None:
    """Retrieve evidence and produce grounded answer with citations."""
    settings = get_settings()
    vector_store = ResearchVectorStore(settings)

    retrieval_k = top_k or settings.retrieval_top_k
    chunks = vector_store.search(query=question, top_k=retrieval_k, company=company)

    if evidence_only:
        console.print("\n[bold cyan]Retrieved evidence[/bold cyan]")
        if not chunks:
            console.print("No chunks matched the query (or the vector store is empty).")
            return
        for i, ch in enumerate(chunks, start=1):
            meta = ch.metadata
            title = str(meta.get("title", "Untitled"))
            console.print(f"\n[bold]{i}.[/bold] {title} (score={ch.score:.4f})")
            console.print(ch.text)
        console.print(
            "\n[dim]Run without --evidence-only to synthesize an answer "
            "with Ollama or OpenAI.[/dim]"
        )
        return

    qa = ResearchQA(settings)
    response = qa.answer_question(question=question, retrieved_chunks=chunks)

    console.print("\n[bold cyan]Answer[/bold cyan]")
    console.print(response.answer)
    console.print("\n[bold cyan]Citations[/bold cyan]")
    for citation in response.citations:
        console.print(f"- {citation}")


if __name__ == "__main__":
    app()

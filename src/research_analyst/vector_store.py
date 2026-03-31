from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from research_analyst.documents import TextChunk

if TYPE_CHECKING:
    from research_analyst.config import Settings


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    metadata: dict[str, str | int]
    score: float


class ResearchVectorStore:
    """Stores chunk embeddings and provides similarity retrieval."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store_file = settings.vector_db_path / f"{settings.collection_name}.json"
        self._store_file.parent.mkdir(parents=True, exist_ok=True)
        self._rows, self._file_embedding_spec = self._load_store()
        self._openai_client = None
        self._local_embedder = None
        if settings.embedding_backend == "openai":
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=settings.openai_api_key)

    def _validate_store_compat(self) -> None:
        if not self._rows:
            return
        current = self._settings.embedding_spec
        if self._file_embedding_spec is None:
            if self._settings.embedding_backend == "local":
                path = self._store_file
                msg = (
                    f"Vector store at {path} has no embedding metadata (likely OpenAI or legacy). "
                    "Delete that file (or the whole .rag_store folder) and run ingest again for "
                    "local embeddings."
                )
                raise RuntimeError(msg)
            return
        if self._file_embedding_spec != current:
            msg = (
                f"Vector store was built with embedding_spec={self._file_embedding_spec!r} but "
                f"current config is {current!r}. Delete the store and re-ingest."
            )
            raise RuntimeError(msg)

    def upsert_chunks(self, chunks: list[TextChunk]) -> int:
        if not chunks:
            return 0

        self._validate_store_compat()
        texts = [chunk.text for chunk in chunks]
        embeddings = self._embed_texts(texts)
        indexed_rows = {str(row["id"]): row for row in self._rows}
        for chunk, embedding in zip(chunks, embeddings, strict=False):
            indexed_rows[chunk.chunk_id] = {
                "id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata,
                "embedding": embedding,
            }
        self._rows = list(indexed_rows.values())
        self._file_embedding_spec = self._settings.embedding_spec
        self._save_rows()
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int,
        company: str | None = None,
    ) -> list[RetrievedChunk]:
        if not self._rows:
            return []

        self._validate_store_compat()
        query_embedding = self._embed_texts([query])[0]
        normalized_company = company.lower() if company else None

        candidates: list[tuple[float, dict[str, object]]] = []
        for row in self._rows:
            metadata = row.get("metadata", {})
            if not isinstance(metadata, dict):
                continue
            if normalized_company and (
                str(metadata.get("company", "")).lower() != normalized_company
            ):
                continue

            embedding = row.get("embedding")
            if not isinstance(embedding, list):
                continue

            score = _cosine_similarity(query_embedding, [float(v) for v in embedding])
            candidates.append((score, row))

        candidates.sort(key=lambda item: item[0], reverse=True)
        selected = candidates[:top_k]
        output_chunks: list[RetrievedChunk] = []
        for score, row in selected:
            metadata = row.get("metadata", {})
            safe_metadata = metadata if isinstance(metadata, dict) else {}
            output_chunks.append(
                RetrievedChunk(
                    text=str(row.get("text", "")),
                    metadata=safe_metadata,
                    score=score,
                )
            )
        return output_chunks

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self._settings.embedding_backend == "openai":
            assert self._openai_client is not None
            response = self._openai_client.embeddings.create(
                model=self._settings.openai_embedding_model,
                input=texts,
            )
            return [entry.embedding for entry in response.data]

        return self._embed_local(texts)

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        if self._local_embedder is None:
            from fastembed import TextEmbedding

            self._local_embedder = TextEmbedding(model_name=self._settings.local_embedding_model)

        out: list[list[float]] = []
        for vector in self._local_embedder.embed(texts):
            out.append([float(x) for x in vector])
        return out

    def _load_store(self) -> tuple[list[dict[str, object]], str | None]:
        if not self._store_file.exists():
            return [], None
        raw = self._store_file.read_text(encoding="utf-8")
        data = json.loads(raw)
        if isinstance(data, list):
            return data, None
        if isinstance(data, dict) and isinstance(data.get("rows"), list):
            rows = data["rows"]
            spec = data.get("embedding_spec")
            return rows if isinstance(rows, list) else [], spec if isinstance(spec, str) else None
        return [], None

    def _save_rows(self) -> None:
        payload = {
            "embedding_spec": self._settings.embedding_spec,
            "rows": self._rows,
        }
        self._store_file.write_text(json.dumps(payload), encoding="utf-8")


def _cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    if not vector_a or not vector_b or len(vector_a) != len(vector_b):
        return -1.0

    dot = sum(a * b for a, b in zip(vector_a, vector_b, strict=False))
    norm_a = sum(a * a for a in vector_a) ** 0.5
    norm_b = sum(b * b for b in vector_b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return -1.0
    return dot / (norm_a * norm_b)

from __future__ import annotations

from dataclasses import dataclass

import httpx

from research_analyst.config import Settings
from research_analyst.vector_store import RetrievedChunk


@dataclass(frozen=True)
class GroundedAnswer:
    answer: str
    citations: list[str]
    used_chunks: list[RetrievedChunk]


class ResearchQA:
    """Generates grounded answers using retrieved evidence chunks."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._openai_client = None
        if settings.chat_backend == "openai":
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=settings.openai_api_key)

    def answer_question(
        self,
        question: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> GroundedAnswer:
        if not retrieved_chunks:
            return GroundedAnswer(
                answer="I could not find relevant evidence in the indexed documents.",
                citations=[],
                used_chunks=[],
            )

        evidence_blocks: list[str] = []
        citations: list[str] = []
        for index, chunk in enumerate(retrieved_chunks, start=1):
            source_path = str(chunk.metadata.get("source_path", "unknown"))
            title = str(chunk.metadata.get("title", "Untitled"))
            year = int(chunk.metadata.get("year", -1))
            year_display = str(year) if year > 0 else "unknown-year"
            citation = f"[{index}] {title} ({year_display}) - {source_path}"
            citations.append(citation)
            evidence_blocks.append(f"[{index}] {chunk.text}")

        prompt = (
            "You are a financial research assistant.\n"
            "Answer the user question using ONLY the evidence blocks below.\n"
            "When making a claim, cite supporting block ids like [1], [3].\n"
            "If evidence is insufficient, say so explicitly.\n\n"
            f"Question:\n{question}\n\n"
            "Evidence:\n"
            + "\n\n".join(evidence_blocks)
        )

        if self._settings.chat_backend == "openai":
            answer = self._answer_openai(prompt)
        else:
            answer = self._answer_ollama(prompt)

        return GroundedAnswer(answer=answer, citations=citations, used_chunks=retrieved_chunks)

    def _answer_openai(self, prompt: str) -> str:
        assert self._openai_client is not None
        completion = self._openai_client.chat.completions.create(
            model=self._settings.openai_chat_model,
            messages=[
                {
                    "role": "system",
                    "content": "Be precise, concise, and grounded in provided evidence.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        return completion.choices[0].message.content or "No answer generated."

    def _answer_ollama(self, prompt: str) -> str:
        base = self._settings.ollama_base_url.rstrip("/")
        url = f"{base}/api/chat"
        payload = {
            "model": self._settings.ollama_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Be precise, concise, and grounded in provided evidence.",
                },
                {"role": "user", "content": prompt},
            ],
            "stream": False,
        }
        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
        except httpx.HTTPError as exc:
            msg = (
                f"Ollama request failed ({exc}). Install Ollama from https://ollama.com, run "
                f"`ollama pull {self._settings.ollama_model}`, ensure the server is running, or "
                "use `analyst query ... --evidence-only` to print retrieved chunks without a model."
            )
            raise RuntimeError(msg) from exc

        data = response.json()
        message = data.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return "No answer generated."
        return content

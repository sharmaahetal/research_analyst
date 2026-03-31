from __future__ import annotations

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

EmbeddingBackend = Literal["local", "openai"]
ChatBackend = Literal["ollama", "openai"]


class Settings(BaseSettings):
    """Runtime configuration for the research analyst application."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embedding_backend: EmbeddingBackend = Field(default="local", alias="EMBEDDING_BACKEND")
    chat_backend: ChatBackend = Field(default="ollama", alias="CHAT_BACKEND")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-4o-mini", alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="OPENAI_EMBEDDING_MODEL",
    )

    local_embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="LOCAL_EMBEDDING_MODEL",
    )

    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.2", alias="OLLAMA_MODEL")

    vector_db_path: Path = Path(".rag_store")
    collection_name: str = "financial_research"
    chunk_size: int = 900
    chunk_overlap: int = 140
    retrieval_top_k: int = 8

    @model_validator(mode="after")
    def require_openai_key_when_needed(self) -> Settings:
        key = self.openai_api_key.strip()
        if self.embedding_backend == "openai" and not key:
            msg = "Set OPENAI_API_KEY when EMBEDDING_BACKEND=openai"
            raise ValueError(msg)
        if self.chat_backend == "openai" and not key:
            msg = "Set OPENAI_API_KEY when CHAT_BACKEND=openai"
            raise ValueError(msg)
        return self

    @property
    def embedding_spec(self) -> str:
        if self.embedding_backend == "openai":
            return f"openai:{self.openai_embedding_model}"
        return f"local:{self.local_embedding_model}"


def get_settings() -> Settings:
    return Settings()

# LLM-Powered Research Analyst

Course-ready **Retrieval-Augmented Generation (RAG)** over **10-K filings** and **analyst reports**. Chunk documents, embed them, retrieve by semantic similarity, then answer with **grounded text** and **inline citation IDs** tied to retrieved passages.

Example question:

> What are Apple's biggest risk factors vs last year?

---

## Features

| Area | Behavior |
|------|----------|
| Ingestion | PDF and plain text under `data/10k/` and `data/analyst_reports/` |
| Chunking | Fixed-size windows with overlap; metadata: company, year, source type, path |
| Embeddings | **Default:** local [FastEmbed](https://qdrant.github.io/fastembed/) (no API key). **Optional:** OpenAI embeddings |
| Retrieval | Cosine similarity over a JSON vector store (`.rag_store/`) |
| Generation | **Default:** [Ollama](https://ollama.com) chat API. **Optional:** OpenAI Chat. **`--evidence-only`:** skip LLM and print retrieved chunks |
| Quality | Prompt constrains answers to provided evidence blocks; citations listed separately |

---

## Requirements

- **Python 3.10+**
- **Internet** on first local ingest (FastEmbed downloads a small ONNX model from Hugging Face)
- For **synthesized answers** without OpenAI: **Ollama** installed and running, with a pulled model (e.g. `llama3.2`)

---

## Installation

```bash
cd /path/to/hetal
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Copy environment template and adjust:

```bash
cp .env.example .env
```

---

## Configuration

All settings are read from the environment (and optional `.env`). Important variables:

| Variable | Default | Purpose |
|----------|---------|---------|
| `EMBEDDING_BACKEND` | `local` | `local` → FastEmbed; `openai` → OpenAI embeddings |
| `CHAT_BACKEND` | `ollama` | `ollama` → local Ollama HTTP API; `openai` → OpenAI chat |
| `OPENAI_API_KEY` | _(empty)_ | Required only if either backend is `openai` |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model when `CHAT_BACKEND=openai` |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model when `EMBEDDING_BACKEND=openai` |
| `LOCAL_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | FastEmbed model id |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Model name passed to Ollama |
| `VECTOR_DB_PATH` | `.rag_store` | Directory for the JSON vector index |
| `COLLECTION_NAME` | `financial_research` | Base name of the store file (`{name}.json`) |
| `CHUNK_SIZE` | `900` | Characters per chunk window |
| `CHUNK_OVERLAP` | `140` | Overlap between consecutive windows |
| `RETRIEVAL_TOP_K` | `8` | Default number of chunks passed to the LLM |

See also commented keys in `.env.example`.

**Switching embedding provider:** delete the store under `VECTOR_DB_PATH` (or the whole `.rag_store` folder) and run **ingest** again. Stored vectors are tagged with an `embedding_spec`; mixing OpenAI and local embeddings in one index is not supported.

---

## Data layout

```
data/
  10k/                 # SEC-style filings
  analyst_reports/     # Broker / research notes
```

Supported extensions per folder: **`.txt`**, **`.md`**, **`.pdf`**.

**Filename metadata:** stems like `apple_2024_10k` or `microsoft-2023-risk` are parsed so the first token group is **company** (lowercased) and the first **4-digit year** is **year**. Use consistent naming for `--company` filters (e.g. `apple`).

---

## CLI reference

Entry point after install: **`analyst`** (see `pyproject.toml`). From source without install:

```bash
PYTHONPATH=src python3 -m research_analyst.cli <command>
```

### `analyst ingest`

| Option | Default | Description |
|--------|---------|-------------|
| `--data-dir` | `data` | Root containing `10k/` and `analyst_reports/` |

Reads files, chunks, embeds, writes/updates `.rag_store/{COLLECTION_NAME}.json`.

### `analyst query`

| Argument / option | Description |
|-----------------|-------------|
| `QUESTION` | Required positional argument |
| `--company` | Optional filter on parsed company (e.g. `apple`) |
| `--top-k` | Override number of chunks to retrieve |
| `--evidence-only` | Print ranked evidence only; **no** Ollama/OpenAI call |

---

## End-to-end run (verified)

The following was run successfully on the sample `data/` tree (three small text files → **3 chunks** after chunking):

```bash
# 1) Fresh index (remove old store if you changed embedding backend)
rm -rf .rag_store

# 2) Ingest
analyst ingest --data-dir data
# Example output: Ingestion complete. Upserted 3 chunks.

# 3a) Full answer — requires Ollama running and a pulled model
ollama serve   # if not already running
ollama pull llama3.2
analyst query "What risks are mentioned for Apple?" --company apple

# 3b) Retrieval-only — no LLM (useful if Ollama is not installed yet)
analyst query "What risks are mentioned for Apple?" --company apple --evidence-only
```

Example **`--evidence-only`** behavior: chunks are printed in similarity order with scores; the last line reminds you to run without the flag for synthesis.

---

## Free stack vs OpenAI

- **Free default:** `EMBEDDING_BACKEND=local`, `CHAT_BACKEND=ollama`, no `OPENAI_API_KEY` needed for ingest or Ollama-backed answers.
- **OpenAI:** set `EMBEDDING_BACKEND=openai` and/or `CHAT_BACKEND=openai` and a valid `OPENAI_API_KEY`. Requires API access and billing where applicable.

---

## Troubleshooting

| Symptom | What to do |
|---------|------------|
| `No documents found to ingest` | Ensure `data/10k/` and/or `data/analyst_reports/` exist and contain `.txt`/`.md`/`.pdf` files |
| OpenAI `429` / `insufficient_quota` | Use local embeddings + Ollama, or add billing / quota on your OpenAI project |
| FastEmbed / ONNX `NO_SUCHFILE` or corrupt cache | Remove the FastEmbed cache (often under `$TMPDIR/fastembed_cache`) and run ingest again |
| `Connection refused` to Ollama | Start the Ollama app or `ollama serve`; confirm `OLLAMA_BASE_URL` and that `ollama pull <OLLAMA_MODEL>` has been run |
| Store / embedding mismatch error | Delete `.rag_store` (or the specific JSON file) and re-ingest with your current `EMBEDDING_BACKEND` and `LOCAL_EMBEDDING_MODEL` / OpenAI embedding model |

---

## Development

```bash
PYTHONPATH=src python3 -m pytest -q
python3 -m ruff check .
```

Tests live under `tests/`; fixtures under `tests/fixtures/data/`.

---

## Project layout

| Path | Role |
|------|------|
| `pyproject.toml` | Package metadata, dependencies, `analyst` console script |
| `.env.example` | Documented environment template |
| `src/research_analyst/config.py` | Settings (`pydantic-settings`) |
| `src/research_analyst/documents.py` | Load PDF/text, chunking, filename parsing |
| `src/research_analyst/vector_store.py` | Embed, persist JSON index, cosine search |
| `src/research_analyst/qa.py` | Grounded prompt + Ollama or OpenAI completion |
| `src/research_analyst/cli.py` | Typer CLI (`ingest`, `query`) |

---

## Security

- **Never commit `.env`** or real API keys. Add `.env` to `.gitignore` (already ignored in this repo).
- If a key was ever committed or shared, **rotate it** in the provider dashboard.

---

## Limitations (pedagogical scope)

- Citations are **chunk-level**, not exact character spans inside a filing.
- Retrieval is **dense vector** search only (no reranker, no hybrid BM25) unless you extend the code.
- Answer quality depends on chunk size, overlap, and how cleanly sources are named and split.

This structure is intentionally readable for coursework and reports; extend `vector_store.py` and `qa.py` for production-style reranking, evaluation harnesses, or structured citations.

# HybridRAG — Agentic Document Q&A & Evaluation Platform

A full-stack, production-engineered Retrieval-Augmented Generation (RAG) application built with **FastAPI**, **LangGraph**, **ChromaDB**, **BM25**, **Cohere Rerank**, **OpenRouter**, **RAGAS**, and **Next.js 14**. Designed for verifiable grounding, zero ungrounded hallucinations, deterministic offline execution, and continuous evaluation gating.

---

## Core Engineering Highlights

| Capability | Implementation | Verified Behavior |
|---|---|---|
| **Hybrid Retrieval** | Dense vector search (`ChromaDB`) + sparse lexical search (`BM25Okapi`) merged via Reciprocal Rank Fusion (`k=60`) and reranked | Subtoken-aware BM25 handles exact IDs/acronyms (e.g., `XR-402`, `BPU-99`) and small corpora; RRF preserves vector + BM25 + fusion scores |
| **Agentic Self-Reflection** | Stateful `LangGraph` loop with `check_context_sufficiency` and `rewrite_query` (`MAX_RETRIES=3`) | Automatically reformulates failing queries up to 3 times; refuses with `INSUFFICIENT_CONTEXT` and `0` citations when evidence is absent |
| **Citation Verification** | Regex citation extraction (`[Source: <filename>, Page: <page>, Chunk: <chunk>]`) cross-checked against retrieved chunks | Preserves original uploaded filenames (not internal disk temp names) and surfaces `Verified` / `Unverified` source cards with excerpts |
| **Bounded LRU Query Cache** | `OrderedDict` cache (`MAX_CACHE_SIZE=256`) with automatic invalidation on document upload or deletion | Repeated queries return in `0ms–15ms` (`cache_hit: true`); stale results never persist across corpus mutations |
| **Dual Execution Modes** | Remote LLM/Embeddings/Rerank (`OpenRouter` + `Cohere`) or deterministic local mode (`USE_REMOTE_MODELS=false`) | Runs fully offline in `<20ms` using 1536-dim SHA-256 hash embeddings, lexical reranking, and extractive grounded synthesis |
| **Live & Batch Evaluation** | Asynchronous `BackgroundTasks` live scoring + 50-question golden dataset synthesis & batch gating (`>= 0.80` faithfulness, `>= 0.75` relevancy) | Uses `RAGAS` in remote mode and an empirical token-grounding + sentence-similarity evaluator locally (with Python 3.14 compatibility fallback) |

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    1. FRONTEND UI (Next.js 14 + Tailwind)               │
│  Framed-Sheet Shell (Navbar) │ Workspace (/) │ Evaluation Lab (/eval)   │
│  - DocumentUpload & DocumentList (PDF, TXT, MD, HTML, URL ingestion)    │
│  - ChatInterface (IME-safe submit, inline citation pills, retry trace)  │
│  - CitationCard rail & EvalDashboard (divided KPI strip, SVG trend)     │
│                                │                                        │
│                        api.ts ──► /api/* rewrite                        │
└────────────────────────────────┼────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        2. BACKEND API (FastAPI)                         │
│             main.py ──► schemas.py (Pydantic v2 Validation)             │
│   ┌────────────────────────────┼────────────────────────────┐           │
│   ▼                            ▼                            ▼           │
│ /documents                   /query                       /eval         │
│ (upload, list, get, del)   (RAG + live eval)     (generate, run, list)  │
└───┬────────────────────────────┬────────────────────────────┬───────────┘
    │                            │                            │
    ▼                            ▼                            ▼
┌───────────────┐        ┌───────────────┐        ┌───────────────────────┐
│ 3. INGESTION  │        │ 4. GENERATION │        │ 5. EVALUATION         │
│ pipeline.py   │        │ chain.py      │        │ eval_runner.py        │
│ ├── loader.py │        │ ├── LangGraph │        │ ├── dataset_generator │
│ └── chunker.py│        │ ├── citations │        │ └── local/RAGAS scorer│
└───────┬───────┘        └───────┬───────┘        └───────────┬───────────┘
        │                        │                            │
        └───────────────────┐    │    ┌───────────────────────┘
                            ▼    ▼    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         6. HYBRID RETRIEVAL                             │
│              hybrid.py (Reciprocal Rank Fusion, k = 60)                 │
│   ┌────────────────────────────┼────────────────────────────┐           │
│   ▼                            ▼                            ▼           │
│ vector_store.py          bm25_store.py                reranker.py       │
│ (ChromaDB Cosine)     (BM25Okapi + Subtokens)     (Cohere / Lexical)    │
└────────────────────────────────┬────────────────────────────────────────┘
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      7. STORAGE & EXTERNAL APIS                         │
│ ├── SQLite (rag.db): documents metadata & eval_runs history             │
│ ├── ChromaDB (chroma_db/): persistent 1536-d dense chunk vectors        │
│ ├── BM25 Corpus (bm25_corpus.json): serialized lexical index            │
│ └── OpenRouter API + Cohere API (when USE_REMOTE_MODELS=true)           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Walkthrough

### 1. Document Ingestion (`backend/ingestion/`)
- **Supported inputs**: `.pdf` (via PyMuPDF `fitz`, page-numbered), `.md`, `.html`/`.htm`, `.txt`, and live `http(s)://` URLs (`BeautifulSoup` HTML cleaning).
- **Source attribution**: Original filenames (`filename` in SQLite `Document`) are preserved as `metadata["source"]` even though raw uploads are stored on disk under `uploads/<doc_id>/original.<ext>`.
- **Chunking**: `RecursiveCharacterTextSplitter` splits pages with configurable `CHUNK_SIZE=700` and `CHUNK_OVERLAP=100`, assigning deterministic `chunk_id`s (`<doc_id>_<page>_<index>`).
- **Atomic index sync & cache invalidation**: Chunks are upserted into ChromaDB, `BM25Store` rebuilds cleanly from ChromaDB's corpus, and `QUERY_CACHE` is invalidated immediately on both upload and deletion. Deleting a document also removes its disk directory under `uploads/<doc_id>`.

### 2. Hybrid Retrieval & Reranking (`backend/retrieval/`)
- **Dense Vector Search (`vector_store.py`)**: Queries ChromaDB (`hnsw:space: cosine`) with OpenRouter `openai/text-embedding-3-small` embeddings in remote mode or 1536-dim deterministic hash embeddings in local mode. Guards empty collections and clamps `n_results` to filtered document counts to avoid Chroma runtime errors.
- **Sparse BM25 Search (`bm25_store.py`)**: Regex tokenizer extracts both compound identifiers (`xr-402`, `bpu-99`) and alphanumeric subtokens (`xr`, `402`), with a small-corpus lexical overlap fallback when `BM25Okapi` IDF zeroes out on `<= 2` chunks.
- **Reciprocal Rank Fusion (`hybrid.py`)**: Merges dense and sparse candidate lists with `1 / (60 + rank + 1)` while preserving individual `score`, `bm25_score`, and `rrf_score`.
- **Reranking (`reranker.py`)**: Uses Cohere `rerank-english-v3.0` in remote mode or density + phrase + section-aware lexical scoring in local mode.

### 3. LangGraph Reflection & Citation Guard (`backend/generation/`)
The compiled `StateGraph` executes:
1. `retrieve_vector` → `retrieve_bm25` → `fuse_results` → `rerank_chunks`
2. `generate_answer`: Grounded LLM synthesis via OpenRouter (`google/gemini-2.5-flash` default) or local extractive answer builder (`_local_answer`) anchored strictly against `original_query` terms so rewrite expansion keywords never trigger false-positive answers.
3. `extract_and_validate_citations`: Verifies every `[Source: ..., Page: ..., Chunk: ...]` tag against `all_chunks_seen` / `reranked_chunks`; returns `[]` on `INSUFFICIENT_CONTEXT` refusals.
4. `check_context_sufficiency` → conditional edge `should_retry`:
   - Sufficient → `END`
   - Insufficient and `retry_count < 3` → `rewrite_query` → loops back to `retrieve_vector`
   - Insufficient and `retry_count >= 3` → `END` (`has_sufficient_context: false`, `citations: []`)

### 4. Evaluation Engine (`backend/evaluation/`)
- **Live Query Evaluation**: Answered queries (`has_sufficient_context=true`) trigger FastAPI `BackgroundTasks` (`_evaluate_live_response_background`) to score **Faithfulness** and **Answer Relevancy** asynchronously without blocking user latency.
- **Golden Dataset Synthesis (`POST /eval/generate`)**: Generates up to 50 QA pairs using `RAGAS TestsetGenerator` in remote mode, or deterministic extractive synthesis in local mode / Ragas fallback, persisted to `backend/evaluation/golden_dataset.json`.
- **Batch Evaluation (`POST /eval/run`)**: Evaluates the full golden dataset and stores per-run summaries and sampled per-question breakdowns in SQLite `eval_runs`, enforcing CI/production thresholds (`MIN_FAITHFULNESS_SCORE=0.80`, `MIN_ANSWER_RELEVANCY_SCORE=0.75`).

---

## Frontend UI (`frontend/`)

Built with **Next.js 14 (App Router)**, **TypeScript**, and **Tailwind CSS** using a crisp light-mode **Framed-Sheet** workspace architecture (`IBM Plex Sans`, tabular numerals, accessible semantics, IME-safe chat submission, and responsive mobile drawers):
- **Workspace (`/`)**:
  - Left document rail: drag-and-drop / file picker upload, URL ingestion, upload progress bar, multi-document scope checkboxes (`Select all` / `Clear`), and document deletion.
  - Center chat panel: starter prompt chips, formatted answers with inline citation badges (`<filename> · p.<page>`), latency/cache/retry badges, collapsible query rewrite trace, and IME-safe Enter submission.
  - Right citations rail (and mobile sheet): `Verified` / `Unverified` badge, rerank/similarity score, and chunk excerpt.
- **Evaluation Lab (`/eval`)**:
  - Divided 4-metric KPI strip (`Latest faithfulness`, `Latest relevancy`, `Pass rate`, `Golden dataset` size).
  - SVG score trend chart comparing faithfulness and answer relevancy against the `0.80` gate.
  - Responsive evaluation history table with expandable per-question breakdowns (`Details`) and one-click `Regenerate dataset` / `Run evaluation` actions.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Returns `status`, `chroma`, `chroma_chunks`, `bm25_docs`, `sqlite`, and active `mode` (`local` \| `remote`) |
| `POST` | `/documents/upload` | Accepts multipart `file` (`pdf`, `txt`, `md`, `html`, `htm`) or JSON `{"url": "https://..."}`; ingests asynchronously |
| `GET` | `/documents` | Lists all ingested documents ordered by `upload_timestamp` descending |
| `GET` | `/documents/{doc_id}` | Fetches single document status (`processing`, `ready`, `failed`) and `chunk_count` |
| `DELETE` | `/documents/{doc_id}` | Deletes document from SQLite, ChromaDB, BM25 corpus, uploaded files, and clears query cache |
| `POST` | `/query` | Executes hybrid RAG pipeline (`{"query": "...", "doc_ids": [...] \| null}`) and returns answer, citations, chunks, latency, retries, and `cache_hit` |
| `POST` | `/eval/generate` | Generates golden QA dataset in background |
| `GET` | `/eval/dataset` | Returns current golden dataset metadata and `num_questions` |
| `POST` | `/eval/run` | Starts batch evaluation against golden dataset (`eval_id`, `status`) |
| `GET` | `/eval/results` | Returns last 20 evaluation runs with scores, pass status, and raw JSON breakdown |

---

## Quick Start (Local Development)

### 1. Environment Configuration
```bash
cp .env.example .env
```
Key variables in `.env`:
- `USE_REMOTE_MODELS=false` — runs completely offline with local hash embeddings, lexical reranker, and empirical local evaluator (set `true` and supply `OPENROUTER_API_KEY` + `COHERE_API_KEY` for remote LLMs/embeddings/reranking).
- `BACKEND_PORT=8000` (or pass `--port` to `uvicorn`).
- `NEXT_PUBLIC_API_URL` — used in Next.js production builds (`next start`) to rewrite `/api/*` requests to the backend. (In `next dev`, `frontend/next.config.mjs` proxies `/api/*` to `http://127.0.0.1:8000`.)

### 2. Run Backend (FastAPI)
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 3. Run Frontend (Next.js)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

For production mode against a custom backend port (e.g., `8001`):
```bash
cd frontend
NEXT_PUBLIC_API_URL=http://127.0.0.1:8001 npm run build
NEXT_PUBLIC_API_URL=http://127.0.0.1:8001 npx next start -p 3000
```

---

## Automated Testing & Verification

Run the backend test suite (ingestion, retrieval, RRF, generation/reflection/caching, evaluation, and FastAPI routes) and verify the production frontend build:

```bash
OPENROUTER_API_KEY=test COHERE_API_KEY=test pytest backend/tests -v
cd frontend && npm run build
```

---

## Production Deployment

- **Backend (Render via `render.yaml`)**: Configure `OPENROUTER_API_KEY`, `COHERE_API_KEY`, and `USE_REMOTE_MODELS=true` in the Render dashboard.
- **Frontend (Vercel via `vercel.json`)**: Set `NEXT_PUBLIC_API_URL` to your deployed backend URL (e.g., `https://rag-backend.onrender.com`) before building.

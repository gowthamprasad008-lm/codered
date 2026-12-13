# PROJECT_CONTEXT.md — TechNova HR Reimbursement Assistant (Codered Prototype)

> **Purpose of this document:** Complete technical handover for a new AI assistant or engineer to take over development immediately without re-explaining the codebase. Every detail below is verified directly from the repository files and test runs on branch `audit-fixes` (commit `3d2b861`).

---

## 1. PROJECT OVERVIEW

- **Project Name:** TechNova HR Reimbursement Assistant (`hr-assistant-frontend` / `TechNova HR Assistant API`).
- **Purpose:** A locally runnable, offline-capable AI HR Reimbursement Assistant that answers employee policy questions using Retrieval-Augmented Generation (RAG) and deterministically computes multi-category travel/expense reimbursements.
- **Problem Statement:** Standard cloud LLM chatbots incur per-token API costs, send internal HR policies to external servers, and hallucinate arithmetic or policy limits when using small models. This prototype runs 100% locally via Ollama + FAISS + FlashRank + SQLite, pairs RAG with a deterministic Python reimbursement calculator, and provides an evaluation harness to benchmark full-document vs. RAG (with/without reranking) and estimate local vs. cloud costs.
- **Target Users:**
  - TechNova full-time, contract, and intern employees checking reimbursement limits, receipt rules, deadlines, and trip eligibility.
  - Project/demo reviewers comparing RAG token savings, retrieval accuracy, latency, and local-vs-cloud cost break-even.
- **Main Features & Functionality:**
  - Clause/section-level policy ingestion with Nomic task prefixes (`search_document: ` / `search_query: `), FAISS `IndexFlatIP` retrieval, and FlashRank cross-encoder reranking.
  - Pre-retrieval role (`full-time`, `contract`, `intern`, `vendor`) and server-enforced active policy version (`2.0`) filtering via `faiss.IDSelectorBatch`.
  - Weak-evidence refusal **without** an LLM call when retrieval returns 0 candidates or scores fall below thresholds.
  - Deterministic Python reimbursement calculator (`calculator.py`) and regex-based multi-turn fact extractor (`context_manager.py`).
  - SQLite-backed conversation history and semantic Q&A cache (`optimized` vs. `baseline` mode).
  - React + Vite UI with live metrics, role filter, active version display, and an Evaluation Benchmark panel backed by real evaluation output.
  - 30-question evaluation suite exporting answers to CSV for manual grading and computing usage/cost metrics.
- **Current Project Objectives:**
  - User manual verification and grading of the 30-question evaluation answers (`backend/eval/eval_answers.csv`).
  - Populating cloud token prices, machine cost, and monthly query volume in `backend/eval/cost_config.json` and recomputing accuracy/cost metrics (`--score-only`).
  - Optional: pulling `qwen2.5:7b` in Ollama to complete the `rag_reranker_on_qwen2.5_7b` benchmark (currently `untested`).

---

## 2. TECHNOLOGY STACK

| Layer | Technology / Library | Version / Model | Where & Why Used |
|---|---|---|---|
| **Frontend** | React | `^19.0.0` | `frontend/src/App.jsx`, `main.jsx` — Chat UI, session sidebar, mode/role controls, live metrics & evaluation dashboard. |
| **Frontend Build** | Vite + `@vitejs/plugin-react` | `^6.0.0` / `^4.3.4` | `frontend/vite.config.js` — Dev server on port `5173` with `/api` proxy to `http://127.0.0.1:8000`; production bundler. |
| **Backend API** | FastAPI + Uvicorn + Pydantic | `>=0.115.0` / `>=0.32.0` / `>=2.9.0` | `backend/app/main.py` — REST API, CORS, lifespan index init, request validation. |
| **HTTP Client** | `httpx` | `>=0.27.0` | `backend/app/rag.py`, `llm.py`, `eval/run_eval.py`, `tests/*.py` — Calls local Ollama HTTP API and integration tests. |
| **Vector Store** | `faiss-cpu` (`IndexFlatIP`) + `numpy` | `>=1.9.0` / `>=2.0.0` | `backend/app/rag.py` — L2-normalized inner product (cosine) search with `faiss.IDSelectorBatch` pre-filtering. |
| **Reranker** | `FlashRank` (`ms-marco-MiniLM-L-12-v2`) | `>=0.2.9` | `backend/app/rag.py` — Local ONNX cross-encoder reranking (`backend/data/flashrank_cache/`). |
| **Local LLM** | Ollama (`qwen2.5:1.5b`) | `1.5B Q4_K_M` | `backend/app/llm.py`, `eval/run_eval.py` — Local `/api/chat` generation with `num_ctx=2048`, `temperature=0.1`. |
| **Local Embeddings** | Ollama (`nomic-embed-text`) | `137M F16` (768-dim) | `backend/app/rag.py` — Local `/api/embed` (with `/api/embeddings` fallback) using `num_ctx=2048`. |
| **Database** | SQLite3 (stdlib) | `hr_assistant.db` | `backend/app/db.py` — Persists `sessions`, `messages`, and `semantic_cache`. |
| **System Telemetry** | `psutil` | `>=6.0.0` | `backend/app/main.py` — Captures backend process RSS memory (MB) and CPU % per request. |
| **Version Control** | Git / GitHub | `origin` = `https://github.com/gowthamprasad008-lm/codered.git` | Branch `audit-fixes` (ahead of `main`). |

**No cloud APIs, external databases, or authentication providers are used.**

---

## 3. COMPLETE PROJECT ARCHITECTURE

### Overall Architecture
1. **Browser (`http://localhost:5173`)**: React SPA (`App.jsx`) sends `/api/*` requests. Vite dev server proxies `/api` to `http://127.0.0.1:8000` (`frontend/vite.config.js`).
2. **FastAPI Backend (`http://127.0.0.1:8000`)**:
   - On startup (`lifespan` in `main.py`), initializes SQLite tables (`db.init_db()`) and loads or rebuilds the FAISS index + `chunks.json` + FlashRank ONNX ranker (`rag.build_or_load_index()`).
   - Handles `/api/chat` with two execution modes (`optimized` vs. `baseline`), two response paths (deterministic `calculator.py` vs. RAG + `llm.py`), and an early refusal path on weak evidence.
3. **Local Ollama Server (`http://127.0.0.1:11434`)**:
   - Serves `/api/tags`, `/api/embed` (or `/api/embeddings`), and `/api/chat`.
4. **Local Persistence (`backend/data/`)**:
   - `hr_assistant.db` (SQLite), `faiss.index` (FAISS binary), `chunks.json` (chunk metadata + text), `eval_results.json` (benchmark summary), `flashrank_cache/` (local ONNX model).

### `/api/chat` Request & Processing Flow (`backend/app/main.py`)
1. **Session & Fact Extraction**: Loads or creates a session in SQLite. Calls `context_manager.extract_facts_from_message()` to merge trip/expense facts into `sessions.facts_json`, and stores the user message in `messages`.
2. **Personalization Detection**: `context_manager.is_calculation_or_personalized_query()` checks if the query involves personal trip/expense calculations.
3. **Semantic Cache Check (`optimized` mode only, when `not is_personalized` and `not user_role`)**:
   - Embeds query via `rag.embed_query()` (`"search_query: " + user_msg`).
   - Scans SQLite `semantic_cache` for `active_version` (`POLICY_VERSION = "2.0"`) using `np.dot`. If cosine similarity `>= 0.88`, increments hit count and returns cached reply (`llm_ms: 0.0`).
4. **Role & Active-Version Pre-Filtered RAG**:
   - Server enforces `active_version = POLICY_VERSION` (`"2.0"`).
   - `rag.retrieve_and_rerank(rag_query, role=user_role, active_version=active_version)` filters `_chunks` by `version` and `roles` **before** FAISS search using `faiss.IDSelectorBatch`, embeds the query, retrieves top `8` (`FAISS_TOP_K`), and reranks with FlashRank to top `4` (`RERANK_TOP_N`).
5. **Response Generation Branching**:
   - **Branch A (Deterministic Calculation):** If `is_personalized` and `calculator.calculate_reimbursement(updated_facts)` returns a result, `calculator.format_authoritative_breakdown()` generates the reply (`llm_ms: 0.0`, `token_source: "deterministic"`).
   - **Branch B (Weak-Evidence Refusal):** If `retrieved_chunks` is empty, `max_rerank_score < 0.25`, or `max_faiss_score < 0.35`, returns a deterministic refusal (`token_source: "refusal_no_llm"`, `llm_ms: 0.0`, `citations: []`) **without** calling Ollama.
   - **Branch C (Local LLM):** Builds system prompt with retrieved chunks (`_build_system_prompt`) + conversation history (`context_manager.build_context_messages`), calls `llm.generate_response()` (`qwen2.5:1.5b`, `num_ctx=2048`), and optionally stores general policy answers in `semantic_cache`.
6. **Persistence & Telemetry:** Saves assistant reply, citations, and metrics (`embedding_ms`, `retrieval_ms`, `reranking_ms`, `llm_ms`, `total_ms`, `prompt_tokens`, `output_tokens`, `token_source`, `memory_mb`, `cpu_percent`) to SQLite and returns JSON.

### Authentication & Authorization Flow
- **None.** There is no user authentication. Role filtering is passed via `ChatRequest.role` (`full-time`, `contract`, `intern`, `vendor`, or `null`).

---

## 4. PROJECT FOLDER STRUCTURE

```text
Codered Prototype/
├── README.md
├── PROJECT_CONTEXT.md                     # (Created now) Full handover documentation
├── HANDOVER_SUMMARY.md                    # (Created now) Concise handover summary
├── backend/
│   ├── requirements.txt                   # Python dependencies
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py                      # Paths, Ollama/model settings, policy limits, RAG thresholds
│   │   ├── main.py                        # FastAPI entry point & all REST endpoints
│   │   ├── rag.py                         # Policy chunking, Nomic embedding, FAISS IDSelectorBatch, FlashRank
│   │   ├── llm.py                         # Ollama /api/tags and /api/chat client + token/latency capture
│   │   ├── db.py                          # SQLite schema & CRUD for sessions, messages, semantic_cache
│   │   ├── context_manager.py             # Regex trip/expense fact extractor & mode-aware history builder
│   │   └── calculator.py                  # Deterministic reimbursement breakdown & special-approval engine
│   ├── policies/                          # 4 Markdown policy files (must stay 4 files for test_regression.py L237)
│   │   ├── POL-TRV-001_travel_accommodation.md  # v2.0 + inactive v1.0 Sec 1.5 (₹300) & active v2.0 Sec 1.6 (₹600)
│   │   ├── POL-MEA-002_meals_per_diem.md        # v2.0 + Sec 2.5 Intern Daily Meal Allowance (₹400)
│   │   ├── POL-TRN-003_local_transportation.md  # v2.0
│   │   └── POL-SUB-004_submission_approval_receipts.md # v2.0
│   ├── data/
│   │   ├── chunks.json                    # 19 indexed policy chunks + corpus SHA-256 hash
│   │   ├── faiss.index                    # FAISS IndexFlatIP binary
│   │   ├── hr_assistant.db                # SQLite DB
│   │   ├── eval_results.json              # Latest evaluation summary read by /api/eval/results
│   │   └── flashrank_cache/               # Local ms-marco-MiniLM-L-12-v2 ONNX weights & tokenizer
│   ├── eval/
│   │   ├── questions_30.json              # 30 eval questions (incl. v2.0, intern, outdated, unanswerable)
│   │   ├── cost_config.json               # Blank pricing/machine/volume config for user to fill
│   │   ├── run_eval.py                    # Eval runner + --score-only CSV grader
│   │   └── eval_answers.csv               # 90 exported answers with blank manual_grade column
│   └── tests/
│       ├── run_tests.py                   # 8 E2E API integration tests
│       ├── test_regression.py             # 13 calculator/fact/reset regression tests
│       └── qa_audit.py                    # Manual QA comparison script
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js                     # Port 5173 + /api -> 127.0.0.1:8000 proxy
    └── src/
        ├── main.jsx                       # React entry point
        ├── index.css                      # Light theme 3-column layout styles
        └── App.jsx                        # Main UI: sidebar, chat, analytics, eval benchmark panel
```

- **Main Entry Points:**
  - Backend: `backend/app/main.py` (`uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000`)
  - Frontend: `frontend/src/main.jsx` (`npm.cmd run dev` in `frontend/`)
  - Evaluation: `backend/eval/run_eval.py`

---

## 5. IMPLEMENTED FEATURES

| Feature | Status | Details & Source Files |
|---|---|---|
| **Policy Ingestion & Chunking** | **Working (Section-level)** | `backend/app/rag.py` (`load_and_chunk_policies`): splits `.md` files by `## ` headings, parses file & per-section `Version:` and `Applies To:`, assigns `POL-XXX#sec-N`. (Chunks by `## Section`, not sub-bullets.) |
| **Nomic Task Prefixes & Hash Rebuild** | **Working** | `backend/app/rag.py`: `"search_document: "` on chunk embeddings, `"search_query: "` via `embed_query()`, `num_ctx=2048` on `/api/embed`. Auto-rebuilds on SHA-256 `corpus_hash` mismatch. |
| **FAISS + FlashRank Retrieval** | **Working** | `backend/app/rag.py` (`retrieve_and_rerank`): `IndexFlatIP` (`top_k=8`) + FlashRank `ms-marco-MiniLM-L-12-v2` (`top_n=4`), with `use_reranker` toggle. |
| **Pre-Retrieval Role & Version Filtering** | **Working** | `backend/app/rag.py`: `_chunk_matches_filter` + `faiss.IDSelectorBatch` restricts FAISS search to matching `roles` and server-selected `POLICY_VERSION = "2.0"`. |
| **Weak-Evidence Refusal (No LLM)** | **Working** | `backend/app/main.py` L283–L307: refuses with `token_source="refusal_no_llm"`, `llm_ms=0.0`, `citations=[]` when `chunks` is empty, `max_rerank_score < 0.25`, or `max_faiss_score < 0.35`. |
| **Deterministic Reimbursement Calculator** | **Working** | `backend/app/calculator.py` + `context_manager.py`: handles multi-tier hotel rates, day-range meals, date-aware combined local transport + airport transfers (`₹1,000/day`), receipt status, and 15-day deadline. |
| **Semantic Cache (`optimized` mode)** | **Working** | `backend/app/db.py` + `main.py`: caches general policy Q&A embeddings in SQLite (`SEMANTIC_CACHE_THRESHOLD = 0.88`), bypassed for personalized queries and role-filtered requests. |
| **Token & Latency Telemetry** | **Working** | `backend/app/llm.py` + `rag.py` + `main.py`: logs `prompt_eval_count`, `eval_count`, `embedding_ms`, `retrieval_ms`, `reranking_ms`, `llm_ms`, `total_ms`, `memory_mb`, `cpu_percent`. |
| **React Dashboard & Eval Panel** | **Working** | `frontend/src/App.jsx`: displays live `/api/health`, `/api/cache/stats`, per-response metrics, role filter, server version, and `/api/eval/results`. |
| **30-Question Evaluation & Cost Config** | **Partial (Awaiting User Grading/Config)** | `backend/eval/run_eval.py`: ran 3 setups (`full_document_qwen2.5_1.5b`, `rag_reranker_on_qwen2.5_1.5b`, `rag_reranker_off_qwen2.5_1.5b`); `rag_reranker_on_qwen2.5_7b` is `untested` (model not installed). Accuracy awaits user `manual_grade` in `eval_answers.csv`; cost awaits user values in `cost_config.json`. |
| **In-Text LLM Citation Verification** | **Not Implemented** | `main.py` builds the JSON `citations` array from `retrieved_chunks`, but does not regex-validate `[POL-...]` strings inside `llm_out["content"]`. |

---

## 6. DATABASE DETAILS

Database file: `backend/data/hr_assistant.db` (SQLite3, initialized in `backend/app/db.py` `init_db()`).

### Tables & Schemas
1. **`sessions`**
   - `id` (`TEXT PRIMARY KEY`) — UUID string
   - `title` (`TEXT NOT NULL`)
   - `facts_json` (`TEXT NOT NULL DEFAULT '{}'`) — JSON dict of extracted trip/expense facts
   - `created_at` (`TEXT NOT NULL`) — UTC ISO-8601
   - `updated_at` (`TEXT NOT NULL`) — UTC ISO-8601
2. **`messages`**
   - `id` (`TEXT PRIMARY KEY`) — UUID string
   - `session_id` (`TEXT NOT NULL`, `FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE`)
   - `role` (`TEXT NOT NULL`) — `"user"` or `"assistant"`
   - `content` (`TEXT NOT NULL`)
   - `citations_json` (`TEXT NOT NULL DEFAULT '[]'`)
   - `metrics_json` (`TEXT NOT NULL DEFAULT '{}'`)
   - `mode` (`TEXT NOT NULL DEFAULT 'optimized'`) — `"optimized"` or `"baseline"`
   - `created_at` (`TEXT NOT NULL`)
3. **`semantic_cache`**
   - `id` (`TEXT PRIMARY KEY`) — UUID string
   - `query_text` (`TEXT NOT NULL`)
   - `embedding_json` (`TEXT NOT NULL`) — JSON list of 768 floats
   - `policy_version` (`TEXT NOT NULL`)
   - `conditions_json` (`TEXT NOT NULL DEFAULT '{}'`)
   - `answer` (`TEXT NOT NULL`)
   - `citations_json` (`TEXT NOT NULL DEFAULT '[]'`)
   - `hits` (`INTEGER NOT NULL DEFAULT 0`)
   - `created_at` (`TEXT NOT NULL`)

### Operations & Status
- Standard `sqlite3.connect(..., check_same_thread=False)` per-call connection in `db.py` (no ORM).
- **Note:** `semantic_cache` is scanned linearly in Python (`_search_semantic_cache` in `main.py` L64–L85), not indexed in FAISS. `PRAGMA foreign_keys = ON` is not explicitly executed, so `delete_session()` manually deletes from `messages` before `sessions` (`db.py` L167–L168).

---

## 7. API DOCUMENTATION

All endpoints are in `backend/app/main.py` (no authentication required):

| Method | Endpoint | Request Payload / Params | Response Format |
|---|---|---|---|
| `GET` | `/api/health` | None | `{"status": "ok", "ollama": {"ok": bool, "models": [...]}, "models": {"llm", "embed", "reranker"}, "policy_version": "2.0", "cache": {"entries", "total_hits"}}` |
| `GET` | `/api/sessions` | None | `[{"id", "title", "facts", "created_at", "updated_at"}, ...]` |
| `POST` | `/api/sessions` | `{"title": "New Conversation"}` | Single session object |
| `GET` | `/api/sessions/{session_id}` | Path: `session_id` | `{"session": {...}, "messages": [...]}` (404 if missing) |
| `DELETE` | `/api/sessions/{session_id}` | Path: `session_id` | `{"status": "deleted"}` |
| `POST` | `/api/sessions/clear` | None | `{"status": "cleared", "deleted_sessions": int}` |
| `GET` | `/api/cache/stats` | None | `{"entries": int, "total_hits": int}` |
| `POST` | `/api/cache/clear` | None | `{"status": "cleared"}` |
| `GET` | `/api/eval/results` | None | Contents of `backend/data/eval_results.json` (or `{"status": "not_run", "setups": []}`) |
| `POST` | `/api/chat` | `{"session_id": str\|null, "message": str (1..2000), "mode": "optimized"\|"baseline", "role": str\|null}` | `{"session_id", "session_title", "facts", "reply", "citations", "calculation", "metrics"}` (503 if Ollama unreachable) |

---

## 8. AI/LLM IMPLEMENTATION

- **Models (`backend/app/config.py`):**
  - Chat LLM: `qwen2.5:1.5b` (`temperature=0.1`, `OLLAMA_NUM_CTX=2048`).
  - Embeddings: `nomic-embed-text` (`EMBED_NUM_CTX=2048`, 768-dim, L2-normalized).
  - Reranker: `ms-marco-MiniLM-L-12-v2` via FlashRank (local ONNX in `backend/data/flashrank_cache/`).
- **Prompt Engineering (`backend/app/main.py` `_build_system_prompt`, L88–L109):**
  - Instructs the model to answer strictly from `TECHNOVA POLICY EXCERPTS (Version 2.0)`, cite `[Policy ID, Section]`, refuse with `"TechNova's current reimbursement policy does not specify this."` when unspecified, and never approve over-limit/late expenses.
  - Largest `full_document_qwen2.5_1.5b` prompt measured in `run_eval.py`: `1,797` tokens (`< 2048`, `truncated_at_num_ctx: false`).
- **RAG & Pre-Filtering (`backend/app/rag.py`):**
  - Indexes 19 chunks across 4 policy files (`chunks.json` + `faiss.index`).
  - Uses `"search_document: "` for chunks and `"search_query: "` for queries.
  - Pre-filters chunk indices by `role` and `active_version` (`"2.0"`) via `faiss.IDSelectorBatch` before `IndexFlatIP` search (`top_k=8`), then FlashRank reranks to `top_n=4`.
  - Refuses without an LLM call if `chunks` is empty, `max_rerank_score < 0.25`, or `max_faiss_score < 0.35`.
- **Context Management (`backend/app/context_manager.py`):**
  - `optimized` mode: injects compact extracted `facts` as a system message + last `4` messages.
  - `baseline` mode: injects last `10` messages without compacted facts, and disables semantic cache.
- **Cost Optimization:**
  - RAG reduces average input tokens from `1,784.9` (full-document) to `461.5` (RAG + reranker, **~74.1% fewer input tokens**) and `494.3` (RAG without reranker, **~72.3% fewer input tokens**).
  - Deterministic calculator bypasses LLM calls (`llm_ms=0.0`) for trip calculations; weak-evidence refusal bypasses LLM calls; semantic cache bypasses retrieval + LLM on repeated general policy questions.
- **Current Limitations:**
  - `qwen2.5:7b` (5.0 GB) runs 84% GPU / 16% CPU on the 6 GB RTX 4050 Laptop GPU and evicts `nomic-embed-text` from VRAM, so its `2,491.8 ms` median latency includes CPU offload / reload overhead.
  - High-level cross-encoder false positives can still pass `0.25` if keywords overlap (e.g., `"international business class flights"` or intern hotel queries when only the intern meal clause is eligible).

---

## 9. ENVIRONMENT AND SETUP

- **Required Software:**
  - Windows (tested on Windows with PowerShell)
  - Python `3.13` (virtual environment at `backend\.venv\`)
  - Node.js `v26.13.0` / npm `11.20.0` (verified)
  - Ollama (`0.40.21`) running at `http://127.0.0.1:11434` with `qwen2.5:1.5b` and `nomic-embed-text` pulled.
- **Environment Variables:**
  - None required in `.env` (all defaults are in `backend/app/config.py`).
  - `PYTHONPATH=backend` is used when invoking Python one-liners outside `uvicorn --app-dir backend`.
- **Install Dependencies:**
  - Backend: `backend\.venv\Scripts\pip.exe install -r backend\requirements.txt`
  - Frontend: `cd frontend && npm.cmd install`
- **Start Commands:**
  - Ollama: `ollama serve`
  - Backend: `backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000`
  - Frontend: `cd frontend && npm.cmd run dev` (opens `http://localhost:5173`)
- **Build & Test Commands:**
  - Frontend build: `cd frontend && npm.cmd run build`
  - Integration tests (requires backend + Ollama running): `backend\.venv\Scripts\python.exe backend\tests\run_tests.py`
  - Regression tests (requires backend + Ollama running): `backend\.venv\Scripts\python.exe backend\tests\test_regression.py`
  - Full evaluation (requires Ollama running): `backend\.venv\Scripts\python.exe backend\eval\run_eval.py`
  - Re-score after manual grading: `backend\.venv\Scripts\python.exe backend\eval\run_eval.py --score-only`

---

## 10. CURRENT PROJECT STATUS

- **Completed:**
  - Full audit + 5-step remediation on branch `audit-fixes` (Nomic prefixes, explicit `num_ctx`, corpus-hash rebuild, weak-evidence refusal without LLM, pre-retrieval role & server-version filtering, 30-question eval + CSV/JSON export, real dashboard eval panel).
  - Fixed stale assertion in `test_regression.py` L83; all `run_tests.py` (8/8) and `test_regression.py` (13/13) pass.
  - Added v2.0 active policy clause (`POL-TRV-001#sec-6`, `₹600/day`) while keeping v1.0 (`POL-TRV-001#sec-5`, `₹300/day`) inactive, and added intern-only clause (`POL-MEA-002#sec-5`, `₹400/day`).
  - Latest eval run (`eval_results.json`):
    - `full_document_qwen2.5_1.5b`: `avg_in=1784.9`, `max_in=1797`, `avg_out=30.2`, `median_lat=548.7ms`, `max_lat=3010.2ms` (`llm_generation_only`).
    - `rag_reranker_on_qwen2.5_1.5b`: `ret_hit=24/24`, `avg_in=461.5` (`~74.1%` saved), `avg_out=25.3`, `median_lat=926.2ms`, `max_lat=1563.9ms` (`embedding + faiss + flashrank + llm_or_refusal`).
    - `rag_reranker_off_qwen2.5_1.5b`: `ret_hit=24/24`, `avg_in=494.3` (`~72.3%` saved), `avg_out=29.6`, `median_lat=789.0ms`, `max_lat=1073.7ms` (`embedding + faiss + llm_or_refusal`).
    - `rag_reranker_on_qwen2.5_7b`: `ret_hit=24/24`, `avg_in=461.5`, `avg_out=37.0`, `median_lat=2491.8ms`, `max_lat=13511.0ms` (84% GPU / 16% CPU on 6 GB RTX 4050).
- **Pending / In Progress:**
  - User manual grading in `backend/eval/eval_answers_graded_work.csv` (120 rows across 4 setups; copy back to `eval_answers.csv` when finished, then run `--score-only`).
  - User filling `backend/eval/cost_config.json` (`cloud_input_price_per_1m_tokens`, `cloud_output_price_per_1m_tokens`, `monthly_machine_cost`, `monthly_queries` are `null`).
- **Last Task Worked On:** Diagnosed `test_regression.py` L83, added v2.0 + intern clauses, verified prompt size `< num_ctx`, documented latency scope, rebuilt index, and reran evaluation (`3d2b861`).

---

## 11. BUGS AND KNOWN ISSUES

1. **Ollama must be started manually (`ollama serve`):** If Ollama is not running on `127.0.0.1:11434`, `/api/health` reports `ollama.ok: false` and `/api/chat` returns `503 Service Unavailable`.
2. **`qwen2.5:7b` not installed:** `rag_reranker_on_qwen2.5_7b` is skipped as `untested` until `ollama pull qwen2.5:7b` is approved and run.
3. **In-text LLM citations not validated:** `main.py` returns the LLM's prose verbatim without checking whether inline `[POL-...]` citations match `retrieved_chunks`.
4. **Calculation responses attach all 4 retrieved chunks as `citations`:** Even when `calculator.py` generates the reply deterministically, `citations` still reflects the 4 chunks from `rag_query`.
5. **Hardcoded `4` policy file count in `test_regression.py` L237:** `assert len(list(POLICIES_DIR.glob("*.md"))) == 4` will fail if a 5th `.md` file is added without updating that test.

---

## 12. IMPORTANT DEVELOPMENT DECISIONS

- **No cloud models, no router, no unapproved downloads:** Everything runs locally on Ollama; `qwen2.5:7b` was NOT pulled without user confirmation.
- **No fabricated metrics or grades:** Accuracy is computed *only* from the user's `manual_grade` in `eval_answers.csv`; cloud cost/machine cost are left `null` in `cost_config.json` until the user fills them; cloud accuracy is explicitly labeled `"not tested"`.
- **Server-controlled active policy version:** `main.py` enforces `active_version = POLICY_VERSION` (`"2.0"`), rather than trusting client-supplied version overrides.
- **Deterministic calculator over LLM math:** Personal reimbursement calculations are computed in `calculator.py` so `qwen2.5:1.5b` never does arithmetic.
- **Do NOT break:** Keep the 4-file structure in `backend/policies/` (or update `test_regression.py` L237 if adding files), preserve `calculator.py` rules, and preserve `flashrank_cache/` for offline execution.

---

## 13. DEVELOPMENT WORKFLOW

- **IDE / Agent:** Developed in Google Antigravity on Windows PowerShell (`c:\Users\leela\OneDrive\Pictures\Documents\Projects\Codered Prototype`).
- **Git Workflow:**
  - Remote `origin`: `https://github.com/gowthamprasad008-lm/codered.git`.
  - `main` holds the initial commit + merge; all audit fixes and evaluation work live on branch `audit-fixes` (commits `45544fc`, `6688350`, `6701493`, `bed4ec9`, `abb49a4`, `3d2b861`), not yet merged/pushed to `origin/main`.
- **Verification Practice:** After every change, rebuild index if policies/chunking changed, run `run_tests.py` + `test_regression.py` against live `uvicorn` + `ollama`, and run `npm.cmd run build` in `frontend/`.

---

## 14. NEXT STEPS

1. **User Manual Verification & Grading (Immediate Next Step):**
   - Review `backend/eval/questions_30.json` expected answers.
   - Fill `manual_grade` (`correct`/`incorrect` or `1`/`0`) for all 90 rows in `backend/eval/eval_answers.csv`.
   - Fill `backend/eval/cost_config.json` with cloud provider pricing, monthly machine cost (e.g., purchase price / 36 + electricity), and monthly query volume.
2. **Recompute Evaluation & Cost Summary:**
   - Run: `backend\.venv\Scripts\python.exe backend\eval\run_eval.py --score-only`
   - Verify `backend/data/eval_results.json` and the React dashboard (`Evaluation Benchmark (Real)` panel) update with graded counts (e.g., `24/30`) and cost/break-even numbers.
3. **Optional `qwen2.5:7b` Comparison:**
   - Ask user before running `ollama pull qwen2.5:7b` (~4.7 GB), then re-run `backend/eval/run_eval.py`.
4. **Optional Merge & Push:**
   - Merge `audit-fixes` into `main` and push to `origin` when the user is ready.

---

## 15. INSTRUCTIONS FOR THE NEW CLAUDE ACCOUNT

- Act as an experienced software engineer and project development partner.
- Inspect the relevant files (`backend/app/*.py`, `backend/eval/*`, `frontend/src/App.jsx`) before suggesting any changes; never assume a feature exists without checking the source code.
- Do **not** unnecessarily rewrite working code (especially `calculator.py`, `context_manager.py`, or `rag.py`); prefer minimal, targeted modifications.
- Never hardcode answers, invent metrics, guess prices, or alter expected answers to make tests pass.
- Give clear, beginner-friendly explanations when needed, with exact file paths, line numbers, and verification commands.
- Always test changes against a running Ollama + FastAPI instance (`run_tests.py`, `test_regression.py`, `npm.cmd run build`) and explain how to verify them.
- Maintain consistency with the existing local-first architecture and ask the user before making major architectural changes or large model downloads.

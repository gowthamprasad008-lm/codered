# HANDOVER_SUMMARY.md — TechNova HR Reimbursement Assistant

## Project Snapshot
- **What it is:** A 100% local, offline-capable HR Reimbursement Assistant (FastAPI + React/Vite + Ollama `qwen2.5:1.5b` & `nomic-embed-text` + FAISS `IndexFlatIP` + FlashRank `ms-marco-MiniLM-L-12-v2` + SQLite).
- **Repo / Branch:** `https://github.com/gowthamprasad008-lm/codered.git` — active work is on branch **`audit-fixes`** (latest commit `3d2b861`).
- **Two Core Paths:**
  1. **Policy Q&A:** Pre-filtered RAG (role + server-selected `POLICY_VERSION = "2.0"` via `faiss.IDSelectorBatch`) → FlashRank reranking → weak-evidence refusal without LLM (`< 0.25` rerank / `< 0.35` FAISS) or `qwen2.5:1.5b` (`num_ctx=2048`).
  2. **Reimbursement Calculations:** Regex fact extraction (`context_manager.py`) → deterministic Python calculator (`calculator.py`, `llm_ms=0.0`).

## Current Progress (Verified on `audit-fixes`)
- **Completed:**
  - Nomic prefixes (`search_document: ` / `search_query: `), explicit `num_ctx=2048`, SHA-256 corpus-hash index rebuild (`19` chunks).
  - Weak-evidence refusal without calling Ollama (`token_source="refusal_no_llm"`).
  - Role (`full-time`, `contract`, `intern`, `vendor`) and server-enforced version (`2.0`) pre-filtering before FAISS search.
  - Added v2.0 changed-limit clause (`POL-TRV-001#sec-6`, `₹600/day`, with v1.0 `₹300/day` inactive) and intern-only clause (`POL-MEA-002#sec-5`, `₹400/day`).
  - Fixed stale `test_regression.py` L83 assertion: `run_tests.py` (**8/8 PASS**), `test_regression.py` (**13/13 PASS**), `frontend` build (**PASS**).
  - Ran 30-question eval (`backend/eval/run_eval.py`, 4 setups × 30 questions = 120 rows):
    - `full_document_qwen2.5_1.5b`: `1,784.9` avg input tokens (max `1,797 < 2048`), median `548.7 ms` (LLM only).
    - `rag_reranker_on_qwen2.5_1.5b`: `461.5` avg input tokens (~74.1% saved), `24/24` retrieval hits, median `926.2 ms` (embed + FAISS + FlashRank + LLM/refusal).
    - `rag_reranker_off_qwen2.5_1.5b`: `494.3` avg input tokens (~72.3% saved), `24/24` retrieval hits, median `789.0 ms` (embed + FAISS + LLM/refusal).
    - `rag_reranker_on_qwen2.5_7b`: `461.5` avg input tokens, `24/24` retrieval hits, median `2,491.8 ms` (84% GPU / 16% CPU on 6 GB RTX 4050).
  - Dashboard (`frontend/src/App.jsx`) displays live metrics and `/api/eval/results`.

## Immediate Next Steps
1. **User Action:** Grade `backend/eval/eval_answers_graded_work.csv` (UTF-8), copy it over `backend/eval/eval_answers.csv`, and fill `backend/eval/cost_config.json` (cloud prices, monthly machine cost, monthly queries).
2. **Run Scorer:** `backend\.venv\Scripts\python.exe backend\eval\run_eval.py --score-only` to populate graded accuracy and cost/break-even in `backend/data/eval_results.json` and the dashboard.
3. **Optional:** Merge `audit-fixes` into `main` when ready.

## Key Constraints for Next Assistant
- Do **not** fabricate metrics, guess prices, or alter expected answers.
- Start `ollama serve` before running backend tests or evaluations.
- Keep `backend/policies/` at 4 `.md` files (or update `test_regression.py` L237).
- Full technical reference is in `PROJECT_CONTEXT.md`.

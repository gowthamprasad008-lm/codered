# TechNova HR Assistant — Cost-Efficient Local RAG Prototype

A locally runnable, offline-capable AI HR Reimbursement Assistant built with:
- **Local LLM**: Ollama (`qwen2.5:1.5b`)
- **Local Embeddings**: Ollama (`nomic-embed-text`)
- **Vector Store**: FAISS (`IndexFlatIP` with L2-normalized embeddings)
- **Reranker**: FlashRank (`ms-marco-MiniLM-L-12-v2`)
- **Persistence & Semantic Cache**: SQLite
- **Backend**: Python 3.13 + FastAPI
- **Frontend**: React + Vite (Light Theme)

## Project Structure

```
Codered Prototype/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── db.py
│   │   ├── rag.py
│   │   ├── calculator.py
│   │   ├── context_manager.py
│   │   ├── llm.py
│   │   └── main.py
│   ├── policies/
│   │   ├── POL-TRV-001_travel_accommodation.md
│   │   ├── POL-MEA-002_meals_per_diem.md
│   │   ├── POL-TRN-003_local_transportation.md
│   │   └── POL-SUB-004_submission_approval_receipts.md
│   ├── data/                  # Generated at runtime (SQLite DB, FAISS index, FlashRank cache)
│   ├── tests/
│   │   └── run_tests.py
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── main.jsx
        ├── index.css
        └── App.jsx
```

## Setup & Run Commands

### 1. Pull Local Ollama Models
```powershell
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
```

### 2. Start Backend
```powershell
backend\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### 3. Start Frontend
```powershell
cd frontend
npm.cmd run dev
```
Open http://localhost:5173 in your browser.

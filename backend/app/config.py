from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
POLICIES_DIR = BASE_DIR / "policies"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "hr_assistant.db"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
CHUNKS_META_PATH = DATA_DIR / "chunks.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
LLM_MODEL = "qwen2.5:1.5b"
EMBED_MODEL = "nomic-embed-text"
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"
OLLAMA_NUM_CTX = 2048
EMBED_NUM_CTX = 2048
NOMIC_DOCUMENT_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "

POLICY_VERSION = "2.0"

# TechNova Policy Limits (INR)
HOTEL_MAX_PER_NIGHT = 2500
MEALS_MAX_PER_DAY = 800
TRANSPORT_MAX_PER_DAY = 1000
SUBMISSION_DEADLINE_DAYS = 15

# RAG & Cache tuning
FAISS_TOP_K = 8
RERANK_TOP_N = 4
RERANK_MIN_SCORE = 0.25
FAISS_MIN_SCORE = 0.35
ENABLE_SEMANTIC_CACHE = True
SEMANTIC_CACHE_THRESHOLD = 0.88

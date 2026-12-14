import json
import os
import re
import time
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import calculator, context_manager, db, llm, rag
from .config import (
    BASE_DIR,
    DATA_DIR,
    EMBED_MODEL,
    ENABLE_SEMANTIC_CACHE,
    EVAL_RESULTS_PATH,
    FAISS_MIN_SCORE,
    LLM_MODEL,
    POLICY_VERSION,
    RERANK_MIN_SCORE,
    RERANKER_MODEL,
    SEMANTIC_CACHE_THRESHOLD,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    try:
        rag.build_or_load_index()
    except Exception as exc:
        print(f"[startup] Deferred RAG index initialization: {exc}")
    yield


app = FastAPI(title="TechNova HR Assistant API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["baseline", "optimized"] = "optimized"
    role: Optional[str] = None


class CreateSessionRequest(BaseModel):
    title: Optional[str] = "New Conversation"


def _get_process_resources() -> dict[str, float]:
    proc = psutil.Process(os.getpid())
    mem_mb = proc.memory_info().rss / (1024 * 1024)
    cpu_pct = psutil.cpu_percent(interval=None)
    return {
        "memory_mb": round(mem_mb, 1),
        "cpu_percent": round(cpu_pct, 1),
    }


def _search_semantic_cache(
    query_vec: list[float],
    policy_version: str,
    role: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    entries = db.get_all_cache_entries(policy_version)
    if not entries:
        return None
    norm_role = role.strip().lower() if role else "default"
    q = np.array(query_vec, dtype=np.float32)
    best_entry = None
    best_sim = -1.0
    for entry in entries:
        entry_role = str(entry.get("conditions", {}).get("role", "default")).strip().lower()
        if entry_role != norm_role:
            continue
        e = np.array(entry["embedding"], dtype=np.float32)
        if e.shape != q.shape:
            continue
        sim = float(np.dot(q, e))
        if sim > best_sim:
            best_sim = sim
            best_entry = entry
    if best_entry is not None and best_sim >= SEMANTIC_CACHE_THRESHOLD:
        best_entry["similarity"] = round(best_sim, 4)
        return best_entry
    return None


def _extract_requested_version(text: str) -> Optional[str]:
    m = re.search(r"\b(?:policy\s+version|version|v)\s*([0-9]+\.[0-9]+)\b", text, re.IGNORECASE)
    return m.group(1) if m else None


def _validate_llm_grounding(
    reply_text: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[bool, Optional[str]]:
    """
    Deterministic check that any Policy IDs and ₹ amounts in the LLM reply
    are grounded in the retrieved active-version chunks.
    """
    retrieved_policy_ids = {c["policy_id"].upper() for c in retrieved_chunks}
    cited_policy_ids = set(re.findall(r"\bPOL-[A-Z]+-\d+\b", reply_text.upper()))
    ungrounded_ids = cited_policy_ids - retrieved_policy_ids
    if ungrounded_ids:
        return False, f"Ungrounded policy citation(s): {', '.join(sorted(ungrounded_ids))}"

    combined_text = "\n".join(c["text"] for c in retrieved_chunks)
    retrieved_amounts = {
        amt.replace(",", "")
        for amt in re.findall(r"₹\s*(\d[\d,]*)", combined_text)
    }
    reply_amounts = {
        amt.replace(",", "")
        for amt in re.findall(r"₹\s*(\d[\d,]*)", reply_text)
    }
    ungrounded_amounts = reply_amounts - retrieved_amounts
    if ungrounded_amounts:
        return False, f"Ungrounded ₹ amount(s): {', '.join(sorted(ungrounded_amounts))}"

    return True, None


def _compute_live_cost_fields(session_id: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute per-answer and running conversation INR cost from cost_config.json and measured stage ms."""
    cfg_path = BASE_DIR / "eval" / "cost_config.json"
    if not cfg_path.exists():
        return {"cost_inr": None, "cloud_cost_inr": None, "conversation_cost_inr": None}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mc = cfg.get("machine_cost_per_month")
    ec = cfg.get("electricity_per_month")
    util = cfg.get("target_utilisation")
    spm = float(cfg.get("seconds_per_month") or 2_592_000)
    ing = float(cfg.get("ingestion_cost_amortised") or 0.0)

    cost_inr: Optional[float] = None
    if mc is not None and ec is not None and util is not None and float(util) > 0:
        cps = (float(mc) + float(ec)) / (spm * float(util))
        stage_ms = (
            float(metrics.get("embedding_ms", 0.0))
            + float(metrics.get("retrieval_ms", 0.0))
            + float(metrics.get("reranking_ms", 0.0))
            + float(metrics.get("llm_ms", 0.0))
        )
        cost_inr = round((stage_ms / 1000.0) * cps + ing, 6)

    in_p = cfg.get("cloud_input_price_per_1m_tokens")
    out_p = cfg.get("cloud_output_price_per_1m_tokens")
    cloud_cost_inr: Optional[float] = None
    if in_p is not None and out_p is not None:
        cloud_cost_inr = round(
            (float(metrics.get("prompt_tokens", 0)) / 1_000_000.0) * float(in_p)
            + (float(metrics.get("output_tokens", 0)) / 1_000_000.0) * float(out_p)
            + ing,
            6,
        )

    conv_cost_inr: Optional[float] = None
    if cost_inr is not None:
        prev_total = 0.0
        for m in db.get_messages(session_id):
            if m.get("role") == "assistant":
                val = (m.get("metrics") or {}).get("cost_inr")
                if isinstance(val, (int, float)):
                    prev_total += float(val)
        conv_cost_inr = round(prev_total + cost_inr, 6)

    return {
        "cost_inr": cost_inr,
        "cloud_cost_inr": cloud_cost_inr,
        "conversation_cost_inr": conv_cost_inr,
    }


def _build_system_prompt(
    retrieved_chunks: list[dict[str, Any]],
    calc_result: Optional[dict[str, Any]],
) -> str:
    policy_context = "\n\n".join(c["text"] for c in retrieved_chunks)
    calc_block = ""
    if calc_result is not None:
        calc_block = "\n\n" + calculator.format_calculation_for_prompt(calc_result)

    return f"""You are TechNova's HR Reimbursement Assistant.
Answer the employee's question strictly using ONLY the TechNova Policy Excerpts and Deterministic Calculation below.

Rules:
1. Ground every policy claim in the retrieved excerpts and cite the Policy ID and Section (e.g., [POL-TRV-001, Section 1.1]).
2. Never invent or assume policy rules that are not in the excerpts. If the policy excerpts do not specify an answer, state clearly: "TechNova's current reimbursement policy does not specify this."
3. When a Deterministic Reimbursement Calculation is present, an authoritative Python Reimbursement Breakdown will be appended directly to your reply. Write ONLY a brief 1-2 sentence policy guidance or clarification note. Do NOT recalculate, modify, or invent any claimed amounts, eligible amounts, policy limits, or approval statuses.
4. Never approve expenses that exceed policy limits or miss the 15-day deadline—state clearly that they require special approval from the reporting manager and Finance Department.
5. If required details (such as actual expense amounts, number of nights/days, or receipt availability) are missing, politely ask concise clarification questions.
6. Keep the response clear, structured, and concise.

TECHNOVA POLICY EXCERPTS (Version {POLICY_VERSION}):
{policy_context}{calc_block}"""


@app.get("/api/health")
def health() -> dict[str, Any]:
    ollama_status = llm.check_ollama_health()
    cache_stats = db.get_cache_stats()
    return {
        "status": "ok",
        "ollama": ollama_status,
        "models": {
            "llm": LLM_MODEL,
            "embed": EMBED_MODEL,
            "reranker": RERANKER_MODEL,
        },
        "policy_version": POLICY_VERSION,
        "cache": cache_stats,
    }


@app.get("/api/sessions")
def list_sessions() -> list[dict[str, Any]]:
    return db.list_sessions()


@app.post("/api/sessions")
def create_session(req: CreateSessionRequest) -> dict[str, Any]:
    return db.create_session(title=req.title or "New Conversation")


@app.get("/api/sessions/{session_id}")
def get_session_detail(session_id: str) -> dict[str, Any]:
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    messages = db.get_messages(session_id)
    return {"session": session, "messages": messages}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    db.delete_session(session_id)
    return {"status": "deleted"}


@app.post("/api/sessions/clear")
def clear_sessions() -> dict[str, Any]:
    deleted = db.clear_all_sessions()
    return {"status": "cleared", "deleted_sessions": deleted}


@app.get("/api/cache/stats")
def cache_stats() -> dict[str, Any]:
    return db.get_cache_stats()


@app.post("/api/cache/clear")
def clear_cache() -> dict[str, str]:
    db.clear_cache()
    return {"status": "cleared"}


@app.get("/api/eval/results")
def eval_results() -> dict[str, Any]:
    if not EVAL_RESULTS_PATH.exists():
        return {"status": "not_run", "setups": []}
    return json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))


@app.get("/api/results/summary")
def results_summary() -> dict[str, Any]:
    summary_path = DATA_DIR / "results_summary.json"
    if not summary_path.exists():
        return {"status": "not_built"}
    return json.loads(summary_path.read_text(encoding="utf-8"))


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    t_total_start = time.perf_counter()
    psutil.cpu_percent(interval=None)  # prime cpu counter

    user_msg = req.message.strip()
    mode = req.mode
    active_version = POLICY_VERSION
    user_role = req.role

    # 1. Ensure session exists
    session = db.get_session(req.session_id) if req.session_id else None
    if session is None:
        title = user_msg[:42] + ("..." if len(user_msg) > 42 else "")
        session = db.create_session(title=title)
    elif session["title"] == "New Conversation":
        title = user_msg[:42] + ("..." if len(user_msg) > 42 else "")
        db.update_session(session["id"], title=title)
        session["title"] = title

    session_id = session["id"]

    # 2. Extract and persist conversation facts
    existing_facts = session.get("facts", {})
    updated_facts = context_manager.extract_facts_from_message(user_msg, existing_facts)
    if updated_facts != existing_facts:
        db.update_session(session_id, facts=updated_facts)

    # Save user message
    db.add_message(session_id=session_id, role="user", content=user_msg, mode=mode)

    is_personalized = context_manager.is_calculation_or_personalized_query(user_msg, updated_facts)

    # 3. In optimized mode, check semantic cache ONLY for non-personalized policy queries (scoped by version + role)
    if ENABLE_SEMANTIC_CACHE and mode == "optimized" and not is_personalized:
        t_emb = time.perf_counter()
        try:
            q_vec = rag.embed_query(user_msg)[0].tolist()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Embedding error: {exc}") from exc
        emb_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)

        hit = _search_semantic_cache(q_vec, active_version, role=user_role)
        if hit is not None:
            db.increment_cache_hit(hit["id"])
            total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
            res = _get_process_resources()
            metrics = {
                "mode": mode,
                "answer_source": "Cache",
                "cache_status": "hit",
                "cache_similarity": hit["similarity"],
                "embedding_ms": emb_ms,
                "retrieval_ms": 0.0,
                "reranking_ms": 0.0,
                "llm_ms": 0.0,
                "total_ms": total_ms,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "token_source": "cached",
                "context_chars": 0,
                "policy_version": POLICY_VERSION,
                **res,
            }
            metrics.update(_compute_live_cost_fields(session_id, metrics))
            db.add_message(
                session_id=session_id,
                role="assistant",
                content=hit["answer"],
                citations=hit["citations"],
                metrics=metrics,
                mode=mode,
            )
            return {
                "session_id": session_id,
                "session_title": session["title"],
                "facts": updated_facts,
                "reply": hit["answer"],
                "citations": hit["citations"],
                "calculation": None,
                "metrics": metrics,
            }

    # 4. Run genuine RAG (FAISS retrieval + FlashRank reranking)
    rag_query = user_msg
    if is_personalized and updated_facts:
        # Enrich short follow-ups with reimbursement keywords for better retrieval
        rag_query = f"{user_msg} hotel meals local transportation receipts submission deadline"

    try:
        rag_result = rag.retrieve_and_rerank(
            rag_query,
            role=user_role,
            active_version=active_version,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"RAG retrieval error: {exc}") from exc

    retrieved_chunks = rag_result["chunks"]
    citations = [
        {
            "policy_id": c["policy_id"],
            "section": c["section"],
            "source": c["source"],
            "rerank_score": c["rerank_score"],
        }
        for c in retrieved_chunks
    ]

    # 5. Deterministic reimbursement calculation
    calc_result = calculator.calculate_reimbursement(updated_facts) if is_personalized else None

    # 6. Build conversation context (excluding the just-inserted current user message)
    all_msgs = db.get_messages(session_id)
    prior_history = all_msgs[:-1] if all_msgs else []
    context_msgs, context_chars = context_manager.build_context_messages(
        prior_history, updated_facts, mode
    )

    # 7. Generate grounded response (100% deterministic for calculations; version/weak-evidence refusal; local LLM + grounding check)
    refused_weak_evidence = False
    requested_version = _extract_requested_version(user_msg)
    if calc_result is not None:
        reply_text = calculator.format_authoritative_breakdown(calc_result)
        llm_out = {
            "content": reply_text,
            "llm_ms": 0.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "token_source": "deterministic",
        }
    elif requested_version is not None and requested_version != active_version:
        refused_weak_evidence = True
        citations = []
        reply_text = (
            f"TechNova's current active reimbursement policy is Version {active_version}; "
            f"requested policy version {requested_version} is inactive and not served."
        )
        llm_out = {
            "content": reply_text,
            "llm_ms": 0.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "token_source": "refusal_inactive_version",
        }
    elif (
        not retrieved_chunks
        or rag_result.get("max_rerank_score", 0.0) < RERANK_MIN_SCORE
        or rag_result.get("max_faiss_score", 0.0) < FAISS_MIN_SCORE
    ):
        refused_weak_evidence = True
        citations = []
        reply_text = (
            "TechNova's current reimbursement policy does not specify this "
            "(insufficient policy evidence found for your query)."
        )
        llm_out = {
            "content": reply_text,
            "llm_ms": 0.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "token_source": "refusal_no_llm",
        }
    else:
        system_prompt = _build_system_prompt(retrieved_chunks, None)
        try:
            llm_out = llm.generate_response(system_prompt, context_msgs, user_msg)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        reply_text = llm_out["content"]
        grounded_ok, _grounding_reason = _validate_llm_grounding(reply_text, retrieved_chunks)
        if not grounded_ok:
            refused_weak_evidence = True
            citations = []
            reply_text = (
                "TechNova's current reimbursement policy does not specify this "
                "(generated response could not be verified against retrieved clauses)."
            )
            llm_out["token_source"] = "refusal_ungrounded"

    # 8. Store reusable policy-level answers in semantic cache (optimized mode only, scoped by version + role)
    if ENABLE_SEMANTIC_CACHE and mode == "optimized" and not is_personalized and not refused_weak_evidence:
        db.insert_cache_entry(
            query_text=user_msg,
            embedding=rag_result["query_embedding"],
            policy_version=active_version,
            conditions={
                "scope": "general_policy",
                "personalized": False,
                "role": user_role.strip().lower() if user_role else "default",
                "policy_version": active_version,
            },
            answer=reply_text,
            citations=citations,
        )

    total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 2)
    res = _get_process_resources()
    tok_src = llm_out["token_source"]
    if tok_src == "deterministic":
        answer_source = "Calculator"
    elif tok_src in ("refusal_no_llm", "refusal_inactive_version", "refusal_ungrounded"):
        answer_source = "Refused"
    else:
        answer_source = "Model"
    metrics = {
        "mode": mode,
        "answer_source": answer_source,
        "cache_status": "disabled" if mode == "baseline" else ("bypass" if is_personalized else "miss"),
        "embedding_ms": rag_result["embedding_ms"],
        "retrieval_ms": rag_result["retrieval_ms"],
        "reranking_ms": rag_result["reranking_ms"],
        "llm_ms": llm_out["llm_ms"],
        "total_ms": total_ms,
        "prompt_tokens": llm_out["prompt_tokens"],
        "output_tokens": llm_out["output_tokens"],
        "token_source": tok_src,
        "context_chars": context_chars,
        "policy_version": POLICY_VERSION,
        **res,
    }
    metrics.update(_compute_live_cost_fields(session_id, metrics))

    db.add_message(
        session_id=session_id,
        role="assistant",
        content=reply_text,
        citations=citations,
        metrics=metrics,
        mode=mode,
    )

    return {
        "session_id": session_id,
        "session_title": session["title"],
        "facts": updated_facts,
        "reply": reply_text,
        "citations": citations,
        "calculation": calc_result,
        "metrics": metrics,
    }

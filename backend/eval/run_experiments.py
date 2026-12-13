"""
Runs:
- Step 4: 4 conversations x 3 turns under BASELINE (top_k=8, no rerank, no cache, full history, qwen2.5:7b)
          and OPTIMISED (rerank top 4, compressed context, cache on, qwen2.5:1.5b),
          exporting conversation_answers.csv with blank manual_grade and reporting deterministic turns separately.
- Step 5: 10-question repeat cache experiment (cache ON vs cache OFF) using qwen2.5:1.5b + reranker.
- Step 6: Updates backend/data/eval_results.json (preserving existing single-turn setups).
"""
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import calculator, context_manager, db, rag  # noqa: E402
from app.config import (  # noqa: E402
    DATA_DIR,
    FAISS_MIN_SCORE,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    POLICY_VERSION,
    RERANK_MIN_SCORE,
)
from app.main import (  # noqa: E402
    _build_system_prompt,
    _extract_requested_version,
    _search_semantic_cache,
    _validate_llm_grounding,
)
from eval.run_eval import (  # noqa: E402
    COST_CONFIG_PATH,
    QUESTIONS_PATH,
    RESULTS_JSON_PATH,
    _call_ollama,
    _compute_cost_metrics,
    _looks_like_refusal,
    _summarize_rows,
)

EVAL_DIR = Path(__file__).resolve().parent
CONVERSATIONS_PATH = EVAL_DIR / "conversations_4x3.json"
CONV_CSV_PATH = EVAL_DIR / "conversation_answers.csv"
SINGLE_CSV_PATH = EVAL_DIR / "eval_answers.csv"

CONV_CSV_FIELDS = [
    "config",
    "conversation_id",
    "turn",
    "role",
    "user_message",
    "expected_clause",
    "retrieved_clause_ids",
    "answer_mode",
    "actual_mode",
    "cache_status",
    "expected_answer",
    "actual_answer",
    "embed_tokens",
    "prompt_tokens",
    "output_tokens",
    "embedding_ms",
    "vector_search_ms",
    "rerank_ms",
    "context_ms",
    "llm_ms",
    "latency_ms",
    "manual_grade",
]


def _run_chat_turn(
    user_msg: str,
    role: str,
    history: list[dict[str, Any]],
    facts: dict[str, Any],
    *,
    model: str,
    top_k: int,
    top_n: int,
    use_reranker: bool,
    use_cache: bool,
    context_mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    updated_facts = context_manager.extract_facts_from_message(user_msg, facts)
    is_personalized = context_manager.is_calculation_or_personalized_query(user_msg, updated_facts)

    embed_tokens = 0
    embedding_ms = 0.0
    vector_search_ms = 0.0
    rerank_ms = 0.0
    context_ms = 0.0
    llm_ms = 0.0
    prompt_tokens = 0
    output_tokens = 0
    cache_status = "disabled" if not use_cache else ("bypass" if is_personalized else "miss")
    retrieved_ids: list[str] = []

    if use_cache and not is_personalized:
        te0 = time.perf_counter()
        q_vec = rag.embed_query(user_msg)[0].tolist()
        embedding_ms = round((time.perf_counter() - te0) * 1000.0, 2)
        embed_tokens = max(1, len(user_msg) // 4)
        hit = _search_semantic_cache(q_vec, POLICY_VERSION, role=role)
        if hit is not None:
            db.increment_cache_hit(hit["id"])
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "reply": hit["answer"],
                "retrieved_clause_ids": [],
                "actual_mode": "cached",
                "cache_status": "hit",
                "embed_tokens": embed_tokens,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "embedding_ms": embedding_ms,
                "vector_search_ms": 0.0,
                "rerank_ms": 0.0,
                "context_ms": 0.0,
                "llm_ms": 0.0,
                "latency_ms": total_ms,
            }, updated_facts

    rag_query = user_msg
    if is_personalized and updated_facts:
        rag_query = f"{user_msg} hotel meals local transportation receipts submission deadline"

    rag_res = rag.retrieve_and_rerank(
        rag_query,
        top_k=top_k,
        top_n=top_n,
        role=role,
        active_version=POLICY_VERSION,
        use_reranker=use_reranker,
    )
    if embedding_ms == 0.0:
        embedding_ms = rag_res["embedding_ms"]
        embed_tokens = max(1, len(rag_query) // 4)
    vector_search_ms = rag_res["retrieval_ms"]
    rerank_ms = rag_res["reranking_ms"]
    chunks = rag_res["chunks"]
    retrieved_ids = [c["id"] for c in chunks]

    calc_result = calculator.calculate_reimbursement(updated_facts) if is_personalized else None

    tc0 = time.perf_counter()
    context_msgs, _ = context_manager.build_context_messages(history, updated_facts, context_mode)
    context_ms = round((time.perf_counter() - tc0) * 1000.0, 2)

    req_ver = _extract_requested_version(user_msg)
    weak_rerank = use_reranker and rag_res.get("max_rerank_score", 0.0) < RERANK_MIN_SCORE
    weak_faiss = rag_res.get("max_faiss_score", 0.0) < FAISS_MIN_SCORE
    refused_guard = False

    if calc_result is not None:
        reply_text = calculator.format_authoritative_breakdown(calc_result)
        actual_mode = "deterministic"
    elif req_ver is not None and req_ver != POLICY_VERSION:
        refused_guard = True
        actual_mode = "refusal"
        reply_text = (
            f"TechNova's current active reimbursement policy is Version {POLICY_VERSION}; "
            f"requested policy version {req_ver} is inactive and not served."
        )
    elif not chunks or weak_rerank or weak_faiss:
        refused_guard = True
        actual_mode = "refusal"
        reply_text = (
            "TechNova's current reimbursement policy does not specify this "
            "(insufficient policy evidence found for your query)."
        )
    else:
        tc1 = time.perf_counter()
        sys_prompt = _build_system_prompt(chunks, None)
        # Flatten into a single user message with history for _call_ollama or send messages directly
        import httpx
        messages = [{"role": "system", "content": sys_prompt}] + context_msgs + [{"role": "user", "content": user_msg}]
        context_ms = round(context_ms + (time.perf_counter() - tc1) * 1000.0, 2)

        tl0 = time.perf_counter()
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_ctx": OLLAMA_NUM_CTX},
                },
            )
            resp.raise_for_status()
            data = resp.json()
        llm_ms = round((time.perf_counter() - tl0) * 1000.0, 2)
        reply_text = data.get("message", {}).get("content", "").strip()
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        output_tokens = int(data.get("eval_count") or 0)

        grounded_ok, _ = _validate_llm_grounding(reply_text, chunks)
        if not grounded_ok:
            refused_guard = True
            actual_mode = "refusal"
            reply_text = (
                "TechNova's current reimbursement policy does not specify this "
                "(generated response could not be verified against retrieved clauses)."
            )
        else:
            actual_mode = "refusal" if _looks_like_refusal(reply_text) else "llm"

    if use_cache and not is_personalized and not refused_guard and calc_result is None:
        db.insert_cache_entry(
            query_text=user_msg,
            embedding=rag_res["query_embedding"],
            policy_version=POLICY_VERSION,
            conditions={"scope": "general_policy", "personalized": False, "role": role, "policy_version": POLICY_VERSION},
            answer=reply_text,
            citations=[{"policy_id": c["policy_id"], "section": c["section"], "source": c["source"], "rerank_score": c["rerank_score"]} for c in chunks],
        )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "reply": reply_text,
        "retrieved_clause_ids": retrieved_ids,
        "actual_mode": actual_mode,
        "cache_status": cache_status,
        "embed_tokens": embed_tokens,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "embedding_ms": embedding_ms,
        "vector_search_ms": vector_search_ms,
        "rerank_ms": rerank_ms,
        "context_ms": context_ms,
        "llm_ms": llm_ms,
        "latency_ms": total_ms,
    }, updated_facts


def _summarize_conv_config(rows: list[dict[str, Any]], config_name: str, cost_cfg: dict[str, Any]) -> dict[str, Any]:
    det_rows = [r for r in rows if r["actual_mode"] == "deterministic"]
    llm_rows = [r for r in rows if r["actual_mode"] != "deterministic"]

    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0}
        lats = [float(r["latency_ms"]) for r in subset]
        in_tok = [int(r["prompt_tokens"]) for r in subset]
        out_tok = [int(r["output_tokens"]) for r in subset]
        stage_ms = {
            k: round(statistics.mean(float(r[k]) for r in subset), 2)
            for k in ("embedding_ms", "vector_search_ms", "rerank_ms", "context_ms", "llm_ms")
        }
        return {
            "count": len(subset),
            "avg_embed_tokens": round(statistics.mean(int(r["embed_tokens"]) for r in subset), 2),
            "avg_input_tokens": round(statistics.mean(in_tok), 1),
            "avg_output_tokens": round(statistics.mean(out_tok), 1),
            "median_latency_ms": round(statistics.median(lats), 1),
            "slowest_latency_ms": round(max(lats), 1),
            "avg_stage_ms": stage_ms,
            "cost": _compute_cost_metrics(statistics.mean(in_tok), statistics.mean(out_tok), stage_ms, cost_cfg),
        }

    return {
        "config": config_name,
        "total_turns": len(rows),
        "grading_status": "pending_manual_grading",
        "graded_count": f"0/{len(rows)}",
        "llm_rag_turns": _stats(llm_rows),
        "deterministic_turns_excluded_from_savings": _stats(det_rows),
    }


def run_conversations(cost_cfg: dict[str, Any]) -> dict[str, Any]:
    convs = json.loads(CONVERSATIONS_PATH.read_text(encoding="utf-8"))
    configs = [
        ("baseline_7b", {"model": "qwen2.5:7b", "top_k": 8, "top_n": 8, "use_reranker": False, "use_cache": False, "context_mode": "baseline"}),
        ("optimised_1.5b", {"model": "qwen2.5:1.5b", "top_k": 8, "top_n": 4, "use_reranker": True, "use_cache": True, "context_mode": "optimized"}),
    ]
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for cfg_name, cfg in configs:
        print(f"[conv] Running {cfg_name} (4 conversations x 3 turns)...")
        db.clear_cache()
        cfg_rows: list[dict[str, Any]] = []
        for conv in convs:
            history: list[dict[str, Any]] = []
            facts: dict[str, Any] = {}
            for t in conv["turns"]:
                res, facts = _run_chat_turn(
                    t["user"],
                    conv["role"],
                    history,
                    facts,
                    **cfg,
                )
                history.append({"role": "user", "content": t["user"]})
                history.append({"role": "assistant", "content": res["reply"]})
                row = {
                    "config": cfg_name,
                    "conversation_id": conv["id"],
                    "turn": t["turn"],
                    "role": conv["role"],
                    "user_message": t["user"],
                    "expected_clause": t["expected_clause"] or "",
                    "retrieved_clause_ids": ";".join(res["retrieved_clause_ids"]),
                    "answer_mode": t["answer_mode"],
                    "actual_mode": res["actual_mode"],
                    "cache_status": res["cache_status"],
                    "expected_answer": t["expected_answer"],
                    "actual_answer": res["reply"],
                    "embed_tokens": res["embed_tokens"],
                    "prompt_tokens": res["prompt_tokens"],
                    "output_tokens": res["output_tokens"],
                    "embedding_ms": res["embedding_ms"],
                    "vector_search_ms": res["vector_search_ms"],
                    "rerank_ms": res["rerank_ms"],
                    "context_ms": res["context_ms"],
                    "llm_ms": res["llm_ms"],
                    "latency_ms": res["latency_ms"],
                    "manual_grade": "",
                }
                cfg_rows.append(row)
                all_rows.append(row)
        summaries.append(_summarize_conv_config(cfg_rows, cfg_name, cost_cfg))

    with CONV_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CONV_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    return {"csv_path": str(CONV_CSV_PATH), "configs": summaries}


def run_cache_experiment(cost_cfg: dict[str, Any]) -> dict[str, Any]:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))[:10]
    results: dict[str, Any] = {}

    for label, use_cache in [("cache_off", False), ("cache_on", True)]:
        print(f"[cache-exp] Running 10 questions x 2 passes ({label})...")
        db.clear_cache()
        pass_rows: dict[str, list[dict[str, Any]]] = {"pass_1_cold": [], "pass_2_repeat": []}
        for p_name in ("pass_1_cold", "pass_2_repeat"):
            for q in questions:
                res, _ = _run_chat_turn(
                    q["question"],
                    q["role"],
                    [],
                    {},
                    model="qwen2.5:1.5b",
                    top_k=8,
                    top_n=4,
                    use_reranker=True,
                    use_cache=use_cache,
                    context_mode="optimized",
                )
                pass_rows[p_name].append(res)

        repeat_rows = pass_rows["pass_2_repeat"]
        hits = sum(1 for r in repeat_rows if r["cache_status"] == "hit")
        lats = [r["latency_ms"] for r in repeat_rows]
        in_tok = [r["prompt_tokens"] for r in repeat_rows]
        out_tok = [r["output_tokens"] for r in repeat_rows]
        stage_ms = {
            k: round(statistics.mean(r[k] for r in repeat_rows), 2)
            for k in ("embedding_ms", "vector_search_ms", "rerank_ms", "context_ms", "llm_ms")
        }
        results[label] = {
            "repeat_questions": len(repeat_rows),
            "cache_hits": f"{hits}/{len(repeat_rows)}",
            "avg_input_tokens": round(statistics.mean(in_tok), 1),
            "avg_output_tokens": round(statistics.mean(out_tok), 1),
            "median_latency_ms": round(statistics.median(lats), 1),
            "slowest_latency_ms": round(max(lats), 1),
            "avg_stage_ms": stage_ms,
            "cost": _compute_cost_metrics(statistics.mean(in_tok), statistics.mean(out_tok), stage_ms, cost_cfg),
        }

    return {"questions_tested": [q["id"] for q in questions], **results}


def main() -> None:
    db.init_db()
    rag.build_or_load_index()
    cost_cfg = json.loads(COST_CONFIG_PATH.read_text(encoding="utf-8"))

    conv_summary = run_conversations(cost_cfg)
    cache_summary = run_cache_experiment(cost_cfg)

    # Preserve existing single-turn setups from eval_answers.csv
    with SINGLE_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
        all_single = list(csv.DictReader(f))
    by_setup: dict[str, list[dict[str, Any]]] = {}
    for r in all_single:
        by_setup.setdefault(r["setup"], []).append(r)
    single_summaries = [
        _summarize_rows(rows, name, is_rag=("full_document" not in name), cost_cfg=cost_cfg)
        for name, rows in by_setup.items()
    ]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy_version": POLICY_VERSION,
        "semantic_cache_enabled": False,
        "question_count": 32,
        "cost_config": cost_cfg,
        "csv_path": str(SINGLE_CSV_PATH),
        "setups": single_summaries,
        "conversations": conv_summary,
        "cache_experiment": cache_summary,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"conversations": conv_summary, "cache_experiment": cache_summary}, indent=2))


if __name__ == "__main__":
    main()

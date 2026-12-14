"""
Evaluation runner for TechNova HR Assistant.

Compares:
1. full_document_qwen2.5_1.5b (all policy docs in prompt, no RAG)
2. rag_reranker_on_qwen2.5_1.5b (FAISS + FlashRank + qwen2.5:1.5b)
3. rag_reranker_off_qwen2.5_1.5b (FAISS only + qwen2.5:1.5b)
4. rag_reranker_on_qwen2.5_7b (if qwen2.5:7b is installed in Ollama; else marked untested)

Usage:
  python backend/eval/run_eval.py              # Run evaluation and export CSV + JSON
  python backend/eval/run_eval.py --score-only # Recompute accuracy from filled manual_grade in CSV
"""
import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import rag  # noqa: E402
from app.main import _extract_requested_version, _validate_llm_grounding  # noqa: E402
from app.config import (  # noqa: E402
    DATA_DIR,
    FAISS_MIN_SCORE,
    OLLAMA_BASE_URL,
    OLLAMA_NUM_CTX,
    POLICIES_DIR,
    POLICY_VERSION,
    RERANK_MIN_SCORE,
)

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "questions_30.json"
COST_CONFIG_PATH = EVAL_DIR / "cost_config.json"
CSV_PATH = EVAL_DIR / "eval_answers.csv"
RESULTS_JSON_PATH = DATA_DIR / "eval_results.json"

CSV_FIELDS = [
    "setup",
    "question_id",
    "category",
    "role",
    "policy_version",
    "question",
    "expected_clause_id",
    "retrieved_clause_ids",
    "retrieval_hit",
    "refused",
    "should_refuse",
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


def _get_installed_models() -> list[str]:
    try:
        with httpx.Client(timeout=5.0) as client:
            r = client.get(f"{OLLAMA_BASE_URL}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def _call_ollama(model: str, system_prompt: str, user_message: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.1,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            },
        )
        resp.raise_for_status()
        data = resp.json()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    content = data.get("message", {}).get("content", "").strip()
    prompt_tokens = data.get("prompt_eval_count")
    output_tokens = data.get("eval_count")
    if prompt_tokens is None or output_tokens is None:
        prompt_tokens = prompt_tokens or max(1, (len(system_prompt) + len(user_message)) // 4)
        output_tokens = output_tokens or max(1, len(content) // 4)
    return {
        "content": content,
        "latency_ms": round(latency_ms, 2),
        "prompt_tokens": int(prompt_tokens),
        "output_tokens": int(output_tokens),
    }


def _load_full_documents_text() -> str:
    parts = []
    for p in sorted(POLICIES_DIR.glob("*.md")):
        parts.append(f"--- {p.name} ---\n{p.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(parts)


def _build_prompt(context_text: str, role: str, policy_version: str) -> str:
    return (
        "You are TechNova's HR Reimbursement Assistant.\n"
        f"Employee role: {role}. Requested policy version: {policy_version}.\n"
        "Answer strictly using ONLY the policy excerpts below. "
        "Cite Policy ID and Section. If the policy excerpts do not specify the answer, "
        "or do not apply to the employee's role or requested policy version, reply strictly: "
        "\"TechNova's current reimbursement policy does not specify this.\"\n\n"
        f"POLICY EXCERPTS:\n{context_text}"
    )


def _looks_like_refusal(answer: str) -> bool:
    low = answer.lower()
    markers = (
        "does not specify",
        "not specified",
        "no matching policy",
        "not covered",
        "insufficient policy evidence",
        "cannot answer",
        "not apply",
    )
    return any(m in low for m in markers)


def _compute_cost_metrics(
    avg_in: float,
    avg_out: float,
    stage_ms: dict[str, float],
    cost_cfg: dict[str, Any],
    avg_total_ms: float = 0.0,
) -> dict[str, Any]:
    in_price = cost_cfg.get("cloud_input_price_per_1m_tokens")
    out_price = cost_cfg.get("cloud_output_price_per_1m_tokens")
    machine_cost = cost_cfg.get("machine_cost_per_month")
    elec_cost = cost_cfg.get("electricity_per_month")
    target_util = cost_cfg.get("target_utilisation")
    seconds_per_month = float(cost_cfg.get("seconds_per_month") or 2_592_000)
    ingestion_amort = cost_cfg.get("ingestion_cost_amortised")
    currency = cost_cfg.get("currency") or "USD"

    cloud_view: dict[str, Any] = {
        "label": "estimated",
        "accuracy_label": "not tested",
        "configured": in_price is not None and out_price is not None,
        "per_stage": None,
        "total_per_query": None,
    }
    if in_price is not None and out_price is not None:
        in_p = float(in_price)
        out_p = float(out_price)
        llm_in_cost = (avg_in / 1_000_000.0) * in_p
        llm_out_cost = (avg_out / 1_000_000.0) * out_p
        ing = float(ingestion_amort) if ingestion_amort is not None else 0.0
        total_c = llm_in_cost + llm_out_cost + ing
        cloud_view["per_stage"] = {
            "embedding": 0.0,
            "vector_search": 0.0,
            "rerank": 0.0,
            "context_processing": 0.0,
            "llm_input": round(llm_in_cost, 6),
            "llm_output": round(llm_out_cost, 6),
            "ingestion_amortised": round(ing, 6),
        }
        cloud_view["total_per_query"] = round(total_c, 6)

    util_val = float(target_util) if target_util is not None else 0.30
    stage_sum_ms = sum(stage_ms.values())
    compute_ms = stage_sum_ms if stage_sum_ms > 0 else float(avg_total_ms)
    compute_sec = compute_ms / 1000.0

    local_view: dict[str, Any] = {
        "configured": (
            machine_cost is not None
            and elec_cost is not None
            and util_val > 0
            and compute_sec > 0
        ),
        "target_utilisation": util_val,
        "compute_seconds": round(compute_sec, 4),
        "cost_per_second": None,
        "capacity_queries_per_month": None,
        "per_stage": None,
        "total_per_query": None,
        "sensitivity": None,
    }
    if local_view["configured"]:
        monthly_fixed = float(machine_cost) + float(elec_cost)
        ing = float(ingestion_amort) if ingestion_amort is not None else 0.0

        def _calc_at_util(u: float) -> dict[str, Any]:
            cps = monthly_fixed / (seconds_per_month * u)
            cap = int((seconds_per_month * u) / compute_sec)
            tot = compute_sec * cps + ing
            return {
                "utilisation": u,
                "cost_per_second": round(cps, 6),
                "total_per_query": round(tot, 6),
                "capacity_queries_per_month": cap,
            }

        at_target = _calc_at_util(util_val)
        cps = monthly_fixed / (seconds_per_month * util_val)
        if stage_sum_ms > 0:
            per_stage = {
                "embedding": round((stage_ms["embedding_ms"] / 1000.0) * cps, 6),
                "vector_search": round((stage_ms["vector_search_ms"] / 1000.0) * cps, 6),
                "rerank": round((stage_ms["rerank_ms"] / 1000.0) * cps, 6),
                "context_processing": round((stage_ms["context_ms"] / 1000.0) * cps, 6),
                "llm": round((stage_ms["llm_ms"] / 1000.0) * cps, 6),
                "ingestion_amortised": round(ing, 6),
            }
        else:
            per_stage = {
                "embedding": 0.0,
                "vector_search": 0.0,
                "rerank": 0.0,
                "context_processing": 0.0,
                "llm": round(compute_sec * cps, 6),
                "ingestion_amortised": round(ing, 6),
            }

        local_view["cost_per_second"] = at_target["cost_per_second"]
        local_view["capacity_queries_per_month"] = at_target["capacity_queries_per_month"]
        local_view["per_stage"] = per_stage
        local_view["total_per_query"] = at_target["total_per_query"]
        local_view["sensitivity"] = {
            "10pct": _calc_at_util(0.10),
            "30pct": _calc_at_util(0.30),
            "60pct": _calc_at_util(0.60),
        }

    break_even = None
    break_even_util_pct = None
    if (
        machine_cost is not None
        and elec_cost is not None
        and cloud_view["total_per_query"]
        and cloud_view["total_per_query"] > 0
    ):
        monthly_fixed = float(machine_cost) + float(elec_cost)
        break_even = int(round(monthly_fixed / cloud_view["total_per_query"]))
        if compute_sec > 0:
            be_util = (monthly_fixed * compute_sec) / (seconds_per_month * cloud_view["total_per_query"])
            break_even_util_pct = round(be_util * 100.0, 2)

    return {
        "currency": currency,
        "cloud_equivalent": cloud_view,
        "local_compute": local_view,
        "estimated_cloud_cost_per_query": cloud_view["total_per_query"],
        "cloud_cost_label": "estimated" if cloud_view["configured"] else "not configured",
        "cloud_accuracy_label": "not tested",
        "local_cost_per_query": local_view["total_per_query"],
        "break_even_queries_per_month": break_even,
        "break_even_utilisation_pct": break_even_util_pct,
    }


def _summarize_rows(
    rows: list[dict[str, Any]],
    setup_name: str,
    is_rag: bool,
    cost_cfg: dict[str, Any],
    latency_includes: str = "",
) -> dict[str, Any]:
    total = len(rows)
    applicable_ret = [r for r in rows if r["expected_clause_id"]]
    ret_hits = sum(1 for r in applicable_ret if str(r["retrieval_hit"]).lower() == "true")

    in_tokens = [int(r["prompt_tokens"]) for r in rows]
    out_tokens = [int(r["output_tokens"]) for r in rows]
    latencies = [float(r["latency_ms"]) for r in rows]

    avg_in = round(statistics.mean(in_tokens), 1) if in_tokens else 0.0
    max_in = max(in_tokens) if in_tokens else 0
    avg_out = round(statistics.mean(out_tokens), 1) if out_tokens else 0.0
    avg_lat = round(statistics.mean(latencies), 2) if latencies else 0.0
    med_lat = round(statistics.median(latencies), 1) if latencies else 0.0
    max_lat = round(max(latencies), 1) if latencies else 0.0

    def _avg_col(col: str) -> float:
        vals = [float(r[col]) for r in rows if str(r.get(col, "")).strip() != ""]
        return round(statistics.mean(vals), 2) if vals else 0.0

    stage_ms = {
        "embedding_ms": _avg_col("embedding_ms"),
        "vector_search_ms": _avg_col("vector_search_ms"),
        "rerank_ms": _avg_col("rerank_ms"),
        "context_ms": _avg_col("context_ms"),
        "llm_ms": _avg_col("llm_ms"),
    }
    avg_embed_tok = _avg_col("embed_tokens")

    # Accuracy calculated ONLY from manual_grade
    graded = [r for r in rows if str(r.get("manual_grade", "")).strip() != ""]
    if len(graded) == total and total > 0:
        correct = sum(1 for r in graded if str(r["manual_grade"]).strip().lower() in ("1", "true", "yes", "correct", "pass"))
        should_refuse_rows = [r for r in graded if str(r["should_refuse"]).lower() == "true"]
        should_answer_rows = [r for r in graded if str(r["should_refuse"]).lower() != "true"]
        correct_refusals = sum(
            1 for r in should_refuse_rows
            if str(r["manual_grade"]).strip().lower() in ("1", "true", "yes", "correct", "pass")
        )
        wrong_refusals = sum(
            1 for r in should_answer_rows
            if str(r["refused"]).lower() == "true"
            and str(r["manual_grade"]).strip().lower() not in ("1", "true", "yes", "correct", "pass")
        )
        grading_status = "graded"
        accuracy = {
            "graded_count": f"{len(graded)}/{total}",
            "answer_correctness": f"{correct}/{total}",
            "answer_correctness_pct": round(100.0 * correct / total, 1),
            "correct_refusals": f"{correct_refusals}/{len(should_refuse_rows)}",
            "wrong_refusals": f"{wrong_refusals}/{len(should_answer_rows)}",
        }
    else:
        grading_status = "pending_manual_grading"
        accuracy = {
            "graded_count": f"{len(graded)}/{total}",
            "answer_correctness": None,
            "answer_correctness_pct": None,
            "correct_refusals": None,
            "wrong_refusals": None,
        }

    return {
        "setup": setup_name,
        "status": "completed",
        "total_questions": total,
        "retrieval_hit_rate": f"{ret_hits}/{len(applicable_ret)}" if is_rag else "N/A",
        "retrieval_hit_pct": round(100.0 * ret_hits / len(applicable_ret), 1) if (is_rag and applicable_ret) else None,
        "grading_status": grading_status,
        "accuracy": accuracy,
        "usage": {
            "avg_embed_tokens": avg_embed_tok,
            "avg_input_tokens": avg_in,
            "max_input_tokens": max_in,
            "num_ctx": OLLAMA_NUM_CTX,
            "truncated_at_num_ctx": max_in >= OLLAMA_NUM_CTX,
            "avg_output_tokens": avg_out,
            "median_latency_ms": med_lat,
            "slowest_latency_ms": max_lat,
            "avg_stage_ms": stage_ms,
            "latency_includes": latency_includes,
        },
        "cost": _compute_cost_metrics(avg_in, avg_out, stage_ms, cost_cfg, avg_total_ms=avg_lat),
    }


def _run_setup(
    setup_name: str,
    model: str,
    use_rag: bool,
    use_reranker: bool,
    questions: list[dict[str, Any]],
    full_docs_text: str,
    top_k: int = 8,
    top_n: int = 4,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for q in questions:
        t0 = time.perf_counter()
        retrieved_ids: list[str] = []
        retrieval_hit: Any = "N/A"
        refused = False
        embed_tokens = 0
        embedding_ms = 0.0
        vector_search_ms = 0.0
        rerank_ms = 0.0
        context_ms = 0.0
        llm_ms = 0.0

        if not use_rag:
            tc0 = time.perf_counter()
            prompt = _build_prompt(full_docs_text, q["role"], q["policy_version"])
            context_ms = round((time.perf_counter() - tc0) * 1000.0, 2)
            out = _call_ollama(model, prompt, q["question"])
            answer = out["content"]
            prompt_tokens = out["prompt_tokens"]
            output_tokens = out["output_tokens"]
            llm_ms = out["latency_ms"]
            refused = _looks_like_refusal(answer)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            rag_res = rag.retrieve_and_rerank(
                q["question"],
                top_k=top_k,
                top_n=top_n,
                role=q["role"],
                active_version=POLICY_VERSION,
                use_reranker=use_reranker,
            )
            embed_tokens = max(1, len(q["question"]) // 4)
            embedding_ms = rag_res["embedding_ms"]
            vector_search_ms = rag_res["retrieval_ms"]
            rerank_ms = rag_res["reranking_ms"]
            chunks = rag_res["chunks"]
            retrieved_ids = [c["id"] for c in chunks]
            if q["expected_clause_id"]:
                retrieval_hit = q["expected_clause_id"] in retrieved_ids
            else:
                retrieval_hit = "N/A"

            weak_rerank = use_reranker and rag_res.get("max_rerank_score", 0.0) < RERANK_MIN_SCORE
            weak_faiss = rag_res.get("max_faiss_score", 0.0) < FAISS_MIN_SCORE
            req_ver = _extract_requested_version(q["question"])
            if req_ver is not None and req_ver != POLICY_VERSION:
                refused = True
                answer = (
                    f"TechNova's current active reimbursement policy is Version {POLICY_VERSION}; "
                    f"requested policy version {req_ver} is inactive and not served."
                )
                prompt_tokens = 0
                output_tokens = 0
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            elif not chunks or weak_rerank or weak_faiss:
                refused = True
                answer = (
                    "TechNova's current reimbursement policy does not specify this "
                    "(insufficient policy evidence found for your query)."
                )
                prompt_tokens = 0
                output_tokens = 0
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            else:
                tc0 = time.perf_counter()
                ctx = "\n\n".join(c["text"] for c in chunks)
                prompt = _build_prompt(ctx, q["role"], q["policy_version"])
                context_ms = round((time.perf_counter() - tc0) * 1000.0, 2)
                out = _call_ollama(model, prompt, q["question"])
                answer = out["content"]
                prompt_tokens = out["prompt_tokens"]
                output_tokens = out["output_tokens"]
                llm_ms = out["latency_ms"]
                grounded_ok, _ = _validate_llm_grounding(answer, chunks)
                if not grounded_ok:
                    refused = True
                    answer = (
                        "TechNova's current reimbursement policy does not specify this "
                        "(generated response could not be verified against retrieved clauses)."
                    )
                else:
                    refused = _looks_like_refusal(answer)
                total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rows.append(
            {
                "setup": setup_name,
                "question_id": q["id"],
                "category": q["category"],
                "role": q["role"],
                "policy_version": q["policy_version"],
                "question": q["question"],
                "expected_clause_id": q["expected_clause_id"] or "",
                "retrieved_clause_ids": ";".join(retrieved_ids),
                "retrieval_hit": retrieval_hit,
                "refused": refused,
                "should_refuse": q["should_refuse"],
                "expected_answer": q["expected_answer"],
                "actual_answer": answer,
                "embed_tokens": embed_tokens,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "embedding_ms": embedding_ms,
                "vector_search_ms": vector_search_ms,
                "rerank_ms": rerank_ms,
                "context_ms": context_ms,
                "llm_ms": llm_ms,
                "latency_ms": total_ms,
                "manual_grade": "",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true", help="Recompute summary from existing eval_answers.csv manual_grade column")
    parser.add_argument("--append-baseline-7b", action="store_true", help="Run rag_baseline_top8_qwen2.5_7b on the 32 questions and append to eval_answers.csv")
    parser.add_argument("--enable-cache", action="store_true", default=False, help="Enable semantic cache during eval (disabled by default)")
    args = parser.parse_args()

    cost_cfg = json.loads(COST_CONFIG_PATH.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    if args.append_baseline_7b:
        rag.build_or_load_index()
        installed = _get_installed_models()
        if not installed:
            raise RuntimeError("Ollama is not reachable on 127.0.0.1:11434")
        if not any(m.startswith("qwen2.5:7b") for m in installed):
            raise RuntimeError("qwen2.5:7b is not installed in Ollama")

        existing_rows: list[dict[str, Any]] = []
        if CSV_PATH.exists():
            with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
                existing_rows = list(csv.DictReader(f))
        existing_rows = [r for r in existing_rows if r.get("setup") != "rag_baseline_top8_qwen2.5_7b"]

        print(f"[eval] Running rag_baseline_top8_qwen2.5_7b ({len(questions)} questions)...")
        base_rows = _run_setup(
            "rag_baseline_top8_qwen2.5_7b",
            "qwen2.5:7b",
            use_rag=True,
            use_reranker=False,
            questions=questions,
            full_docs_text="",
            top_k=8,
            top_n=8,
        )
        all_rows = existing_rows + base_rows
        for r in all_rows:
            for k in CSV_FIELDS:
                r.setdefault(k, "")

        with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)

        by_setup: dict[str, list[dict[str, Any]]] = {}
        for r in all_rows:
            by_setup.setdefault(r["setup"], []).append(r)
        summaries = [
            _summarize_rows(rows, name, is_rag=("full_document" not in name), cost_cfg=cost_cfg)
            for name, rows in by_setup.items()
        ]
    elif args.score_only:
        if not CSV_PATH.exists():
            raise FileNotFoundError(f"{CSV_PATH} not found")
        with CSV_PATH.open("r", encoding="utf-8", newline="") as f:
            all_rows = list(csv.DictReader(f))
        by_setup: dict[str, list[dict[str, Any]]] = {}
        for r in all_rows:
            by_setup.setdefault(r["setup"], []).append(r)
        summaries = [
            _summarize_rows(rows, name, is_rag=("full_document" not in name), cost_cfg=cost_cfg)
            for name, rows in by_setup.items()
        ]
        if "rag_reranker_on_qwen2.5_7b" not in by_setup:
            summaries.append(
                {
                    "setup": "rag_reranker_on_qwen2.5_7b",
                    "status": "untested",
                    "reason": "Model qwen2.5:7b not installed locally in Ollama",
                }
            )
    else:
        rag.build_or_load_index()
        installed = _get_installed_models()
        if not installed:
            raise RuntimeError("Ollama is not reachable on 127.0.0.1:11434")

        full_docs_text = _load_full_documents_text()
        all_rows: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []

        setups = [
            ("full_document_qwen2.5_1.5b", "qwen2.5:1.5b", False, False, "llm_generation_only (no embedding, no reranking)"),
            ("rag_reranker_on_qwen2.5_1.5b", "qwen2.5:1.5b", True, True, "embedding + faiss_retrieval + flashrank_reranking + llm_or_refusal"),
            ("rag_reranker_off_qwen2.5_1.5b", "qwen2.5:1.5b", True, False, "embedding + faiss_retrieval + llm_or_refusal (no reranking)"),
        ]
        for setup_name, model, use_rag, use_reranker, lat_desc in setups:
            print(f"[eval] Running {setup_name} ({len(questions)} questions)...")
            rows = _run_setup(setup_name, model, use_rag, use_reranker, questions, full_docs_text)
            all_rows.extend(rows)
            summaries.append(_summarize_rows(rows, setup_name, is_rag=use_rag, cost_cfg=cost_cfg, latency_includes=lat_desc))

        if any(m.startswith("qwen2.5:7b") for m in installed):
            print(f"[eval] Running rag_reranker_on_qwen2.5_7b ({len(questions)} questions)...")
            rows_7b = _run_setup("rag_reranker_on_qwen2.5_7b", "qwen2.5:7b", True, True, questions, full_docs_text)
            all_rows.extend(rows_7b)
            summaries.append(_summarize_rows(rows_7b, "rag_reranker_on_qwen2.5_7b", is_rag=True, cost_cfg=cost_cfg, latency_includes="embedding + faiss_retrieval + flashrank_reranking + llm_or_refusal"))
        else:
            print("[eval] Skipping rag_reranker_on_qwen2.5_7b (not installed locally)")
            summaries.append(
                {
                    "setup": "rag_reranker_on_qwen2.5_7b",
                    "status": "untested",
                    "reason": "Model qwen2.5:7b not installed locally in Ollama",
                }
            )

        with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy_version": POLICY_VERSION,
        "semantic_cache_enabled": bool(args.enable_cache),
        "question_count": len(questions),
        "cost_config": cost_cfg,
        "csv_path": str(CSV_PATH),
        "setups": summaries,
    }
    if args.score_only and RESULTS_JSON_PATH.exists():
        prev = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
        conv_csv = EVAL_DIR / "conversation_answers.csv"
        if conv_csv.exists():
            with conv_csv.open("r", encoding="utf-8", newline="") as cf:
                crows = list(csv.DictReader(cf))
            conv_configs = []
            for cfg_name in ("baseline_7b", "optimised_1.5b"):
                sub = [r for r in crows if r["config"] == cfg_name]
                if not sub:
                    continue
                det = [r for r in sub if r["actual_mode"] == "deterministic"]
                llm = [r for r in sub if r["actual_mode"] != "deterministic"]

                def _cstats(subset: list[dict[str, Any]]) -> dict[str, Any]:
                    in_t = [int(r["prompt_tokens"]) for r in subset]
                    out_t = [int(r["output_tokens"]) for r in subset]
                    lats = [float(r["latency_ms"]) for r in subset]
                    sms = {
                        k: round(statistics.mean(float(r[k]) for r in subset), 2)
                        for k in ("embedding_ms", "vector_search_ms", "rerank_ms", "context_ms", "llm_ms")
                    }
                    a_in = round(statistics.mean(in_t), 1)
                    a_out = round(statistics.mean(out_t), 1)
                    a_lat = round(statistics.mean(lats), 2)
                    return {
                        "count": len(subset),
                        "avg_embed_tokens": round(statistics.mean(int(r["embed_tokens"]) for r in subset), 2),
                        "avg_input_tokens": a_in,
                        "avg_output_tokens": a_out,
                        "median_latency_ms": round(statistics.median(lats), 1),
                        "slowest_latency_ms": round(max(lats), 1),
                        "avg_stage_ms": sms,
                        "cost": _compute_cost_metrics(a_in, a_out, sms, cost_cfg, avg_total_ms=a_lat),
                    }

                llm_eval = [r for r in sub if r["answer_mode"] != "deterministic"]
                c_llm = sum(1 for r in llm_eval if r["manual_grade"] == "1")
                c_all = sum(1 for r in sub if r["manual_grade"] == "1")
                conv_configs.append({
                    "config": cfg_name,
                    "total_turns": len(sub),
                    "grading_status": "graded",
                    "graded_count": f"{len(sub)}/{len(sub)}",
                    "accuracy_all_turns": f"{c_all}/{len(sub)}",
                    "accuracy_llm_refusal_turns": f"{c_llm}/{len(llm_eval)}",
                    "llm_rag_turns": _cstats(llm),
                    "deterministic_turns_excluded_from_savings": _cstats(det),
                })
            payload["conversations"] = {"csv_path": str(conv_csv), "configs": conv_configs}
        if "cache_experiment" in prev:
            payload["cache_experiment"] = prev["cache_experiment"]
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

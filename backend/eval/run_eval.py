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
    "prompt_tokens",
    "output_tokens",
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


def _compute_cost_metrics(avg_in: float, avg_out: float, cost_cfg: dict[str, Any]) -> dict[str, Any]:
    in_price = cost_cfg.get("cloud_input_price_per_1m_tokens")
    out_price = cost_cfg.get("cloud_output_price_per_1m_tokens")
    machine_cost = cost_cfg.get("monthly_machine_cost")
    monthly_queries = cost_cfg.get("monthly_queries")
    currency = cost_cfg.get("currency") or "USD"

    est_cloud = None
    if in_price is not None and out_price is not None:
        est_cloud = round((avg_in / 1_000_000.0) * float(in_price) + (avg_out / 1_000_000.0) * float(out_price), 6)

    local_cost = None
    if machine_cost is not None and monthly_queries is not None and float(monthly_queries) > 0:
        local_cost = round(float(machine_cost) / float(monthly_queries), 6)

    break_even = None
    if machine_cost is not None and est_cloud is not None and est_cloud > 0:
        break_even = int(round(float(machine_cost) / est_cloud))

    return {
        "currency": currency,
        "estimated_cloud_cost_per_query": est_cloud,
        "cloud_cost_label": "estimated" if est_cloud is not None else "not configured",
        "cloud_accuracy_label": "not tested",
        "local_cost_per_query": local_cost,
        "break_even_queries_per_month": break_even,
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
    med_lat = round(statistics.median(latencies), 1) if latencies else 0.0
    max_lat = round(max(latencies), 1) if latencies else 0.0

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
            "avg_input_tokens": avg_in,
            "max_input_tokens": max_in,
            "num_ctx": OLLAMA_NUM_CTX,
            "truncated_at_num_ctx": max_in >= OLLAMA_NUM_CTX,
            "avg_output_tokens": avg_out,
            "median_latency_ms": med_lat,
            "slowest_latency_ms": max_lat,
            "latency_includes": latency_includes,
        },
        "cost": _compute_cost_metrics(avg_in, avg_out, cost_cfg),
    }


def _run_setup(
    setup_name: str,
    model: str,
    use_rag: bool,
    use_reranker: bool,
    questions: list[dict[str, Any]],
    full_docs_text: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for q in questions:
        t0 = time.perf_counter()
        retrieved_ids: list[str] = []
        retrieval_hit: Any = "N/A"
        refused = False

        if not use_rag:
            prompt = _build_prompt(full_docs_text, q["role"], q["policy_version"])
            out = _call_ollama(model, prompt, q["question"])
            answer = out["content"]
            prompt_tokens = out["prompt_tokens"]
            output_tokens = out["output_tokens"]
            refused = _looks_like_refusal(answer)
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        else:
            rag_res = rag.retrieve_and_rerank(
                q["question"],
                role=q["role"],
                active_version=POLICY_VERSION,
                use_reranker=use_reranker,
            )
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
                ctx = "\n\n".join(c["text"] for c in chunks)
                prompt = _build_prompt(ctx, q["role"], q["policy_version"])
                out = _call_ollama(model, prompt, q["question"])
                answer = out["content"]
                prompt_tokens = out["prompt_tokens"]
                output_tokens = out["output_tokens"]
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
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "latency_ms": total_ms,
                "manual_grade": "",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true", help="Recompute summary from existing eval_answers.csv manual_grade column")
    parser.add_argument("--enable-cache", action="store_true", default=False, help="Enable semantic cache during eval (disabled by default)")
    args = parser.parse_args()

    cost_cfg = json.loads(COST_CONFIG_PATH.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    if args.score_only:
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
    RESULTS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

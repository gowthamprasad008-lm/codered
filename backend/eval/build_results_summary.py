"""
Read-only aggregator that builds backend/data/results_summary.json from:
- backend/eval/eval_answers_graded_work.csv (or eval_answers.csv)
- backend/eval/conversation_answers_graded_work.csv (or conversation_answers.csv)
- backend/data/eval_results.json
- backend/eval/cost_config.json
"""
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"

COST_CONFIG_PATH = EVAL_DIR / "cost_config.json"
EVAL_RESULTS_PATH = DATA_DIR / "eval_results.json"
SUMMARY_PATH = DATA_DIR / "results_summary.json"

SINGLE_GRADED_PATH = EVAL_DIR / "eval_answers_graded_work.csv"
SINGLE_FALLBACK_PATH = EVAL_DIR / "eval_answers.csv"
CONV_GRADED_PATH = EVAL_DIR / "conversation_answers_graded_work.csv"
CONV_FALLBACK_PATH = EVAL_DIR / "conversation_answers.csv"


def _load_csv(primary: Path, fallback: Path) -> list[dict[str, str]]:
    path = primary if primary.exists() else fallback
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _cost_per_second(cost_cfg: dict[str, Any], util: float) -> float:
    monthly_fixed = float(cost_cfg["machine_cost_per_month"]) + float(cost_cfg["electricity_per_month"])
    seconds_per_month = float(cost_cfg.get("seconds_per_month") or 2_592_000)
    return monthly_fixed / (seconds_per_month * util)


def _cloud_cost_for_tokens(avg_in: float, avg_out: float, cost_cfg: dict[str, Any]) -> dict[str, Any]:
    in_p = float(cost_cfg["cloud_input_price_per_1m_tokens"])
    out_p = float(cost_cfg["cloud_output_price_per_1m_tokens"])
    ing = float(cost_cfg.get("ingestion_cost_amortised") or 0.0)
    llm_in = (avg_in / 1_000_000.0) * in_p
    llm_out = (avg_out / 1_000_000.0) * out_p
    return {
        "label": "estimated",
        "accuracy_label": "not tested",
        "per_stage": {
            "embedding": 0.0,
            "vector_search": 0.0,
            "rerank": 0.0,
            "context_processing": 0.0,
            "llm_input": round(llm_in, 6),
            "llm_output": round(llm_out, 6),
            "ingestion_amortised": round(ing, 6),
        },
        "total_per_query": round(llm_in + llm_out + ing, 6),
    }


def _local_cost_for_ms(stage_ms: dict[str, float], total_ms: float, cost_cfg: dict[str, Any], util: float) -> dict[str, Any]:
    cps = _cost_per_second(cost_cfg, util)
    ing = float(cost_cfg.get("ingestion_cost_amortised") or 0.0)
    stage_sum = sum(stage_ms.values())
    compute_ms = stage_sum if stage_sum > 0 else total_ms
    if stage_sum > 0:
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
            "llm": round((compute_ms / 1000.0) * cps, 6),
            "ingestion_amortised": round(ing, 6),
        }
    tot = (compute_ms / 1000.0) * cps + ing
    return {
        "cost_per_second": round(cps, 6),
        "compute_seconds": round(compute_ms / 1000.0, 4),
        "per_stage": per_stage,
        "total_per_query": round(tot, 6),
    }


def _quality_counts(rows: list[dict[str, str]], is_single: bool = True) -> dict[str, Any]:
    graded = [r for r in rows if r.get("manual_grade", "").strip() in ("0", "1")]
    correct = sum(1 for r in graded if r["manual_grade"].strip() == "1")
    wa = sum(1 for r in graded if r.get("error_type") == "wrong_answer")
    fr = sum(1 for r in graded if r.get("error_type") == "false_refusal")
    wr = sum(1 for r in graded if r.get("error_type") == "wrong_refusal")
    out: dict[str, Any] = {
        "total": len(rows),
        "graded": len(graded),
        "correct": correct,
        "wrong_answer": wa,
        "false_refusal": fr,
        "wrong_refusal": wr,
        "accuracy_pct": round(100.0 * correct / len(graded), 1) if graded else None,
        "grade_source": "AI-drafted" if graded else "ungraded",
    }
    if is_single:
        ref_rows = [r for r in graded if r.get("should_refuse", "").lower() == "true"]
        ref_ok = sum(1 for r in ref_rows if r["manual_grade"].strip() == "1")
        out["correct_refusals"] = f"{ref_ok}/{len(ref_rows)}"
    return out


def main() -> None:
    cost_cfg = json.loads(COST_CONFIG_PATH.read_text(encoding="utf-8"))
    eval_res = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    single_rows = _load_csv(SINGLE_GRADED_PATH, SINGLE_FALLBACK_PATH)
    conv_rows = _load_csv(CONV_GRADED_PATH, CONV_FALLBACK_PATH)

    util = float(cost_cfg.get("target_utilisation") or 0.30)
    seconds_per_month = float(cost_cfg.get("seconds_per_month") or 2_592_000)
    monthly_fixed = float(cost_cfg["machine_cost_per_month"]) + float(cost_cfg["electricity_per_month"])
    currency = cost_cfg.get("currency", "INR")

    # b) Single-turn per-query stats for the 3 graded setups
    single_by_setup: dict[str, list[dict[str, str]]] = {}
    for r in single_rows:
        single_by_setup.setdefault(r["setup"], []).append(r)

    single_summary: dict[str, Any] = {}
    for setup_name in ("rag_baseline_top8_qwen2.5_7b", "rag_reranker_on_qwen2.5_7b", "rag_reranker_on_qwen2.5_1.5b"):
        srows = single_by_setup[setup_name]
        avg_in = statistics.mean(float(r["prompt_tokens"]) for r in srows)
        avg_out = statistics.mean(float(r["output_tokens"]) for r in srows)
        avg_lat = statistics.mean(float(r["latency_ms"]) for r in srows)
        med_lat = statistics.median(float(r["latency_ms"]) for r in srows)
        stage_ms = {
            k: statistics.mean(float(r[k]) for r in srows if str(r.get(k, "")).strip() != "")
            if any(str(r.get(k, "")).strip() != "" for r in srows) else 0.0
            for k in ("embedding_ms", "vector_search_ms", "rerank_ms", "context_ms", "llm_ms")
        }
        cloud_c = _cloud_cost_for_tokens(avg_in, avg_out, cost_cfg)
        local_c = _local_cost_for_ms(stage_ms, avg_lat, cost_cfg, util)
        be_util = (monthly_fixed * local_c["compute_seconds"]) / (seconds_per_month * cloud_c["total_per_query"])
        single_summary[setup_name] = {
            "avg_input_tokens": round(avg_in, 1),
            "avg_output_tokens": round(avg_out, 1),
            "avg_latency_ms": round(avg_lat, 1),
            "median_latency_ms": round(med_lat, 1),
            "local_cost_per_query": local_c["total_per_query"],
            "cloud_cost_per_query": cloud_c["total_per_query"],
            "break_even_utilisation_pct": round(be_util * 100.0, 2),
            "local_per_stage": local_c["per_stage"],
            "cloud_per_stage": cloud_c["per_stage"],
            "quality": _quality_counts(srows, is_single=True),
        }

    # a) Per-1,000-conversation cost (ALL 12 turns across 4 conversations, calculator turns included)
    conv_summary: dict[str, Any] = {}
    for cfg_name, label in (("baseline_7b", "Baseline"), ("optimised_1.5b", "Technova")):
        crows = [r for r in conv_rows if r["config"] == cfg_name]
        num_convs = 4.0
        turns_per_conv = len(crows) / num_convs  # 3.0
        avg_in_turn = statistics.mean(float(r["prompt_tokens"]) for r in crows)
        avg_out_turn = statistics.mean(float(r["output_tokens"]) for r in crows)
        avg_lat_turn = statistics.mean(float(r["latency_ms"]) for r in crows)
        stage_ms_turn = {
            k: statistics.mean(float(r[k]) for r in crows)
            for k in ("embedding_ms", "vector_search_ms", "rerank_ms", "context_ms", "llm_ms")
        }
        cloud_turn = _cloud_cost_for_tokens(avg_in_turn, avg_out_turn, cost_cfg)
        local_turn = _local_cost_for_ms(stage_ms_turn, avg_lat_turn, cost_cfg, util)
        conv_summary[cfg_name] = {
            "label": label,
            "conversations": int(num_convs),
            "total_turns": len(crows),
            "avg_input_tokens_per_conv": round(avg_in_turn * turns_per_conv, 1),
            "avg_output_tokens_per_conv": round(avg_out_turn * turns_per_conv, 1),
            "total_tokens_per_conv": round((avg_in_turn + avg_out_turn) * turns_per_conv, 1),
            "local_cost_per_1000_conv": round(local_turn["total_per_query"] * turns_per_conv * 1000.0, 2),
            "cloud_cost_per_1000_conv": round(cloud_turn["total_per_query"] * turns_per_conv * 1000.0, 2),
            "local_cost_per_turn": local_turn["total_per_query"],
            "cloud_cost_per_turn": cloud_turn["total_per_query"],
            "stage_ms_per_turn": {k: round(v, 2) for k, v in stage_ms_turn.items()},
            "local_per_stage_per_turn": local_turn["per_stage"],
            "cloud_per_stage_per_turn": cloud_turn["per_stage"],
            "quality": _quality_counts(crows, is_single=False),
        }

    # c) 3-step savings breakdown
    savings_steps = [
        {
            "step": "1. Baseline (7B, top-8)",
            "setup": "rag_baseline_top8_qwen2.5_7b",
            "local_cost": single_summary["rag_baseline_top8_qwen2.5_7b"]["local_cost_per_query"],
            "cloud_cost": single_summary["rag_baseline_top8_qwen2.5_7b"]["cloud_cost_per_query"],
            "avg_input_tokens": single_summary["rag_baseline_top8_qwen2.5_7b"]["avg_input_tokens"],
            "accuracy": f"{single_summary['rag_baseline_top8_qwen2.5_7b']['quality']['correct']}/32",
        },
        {
            "step": "2. + Fewer tokens (7B, rerank top-4)",
            "setup": "rag_reranker_on_qwen2.5_7b",
            "local_cost": single_summary["rag_reranker_on_qwen2.5_7b"]["local_cost_per_query"],
            "cloud_cost": single_summary["rag_reranker_on_qwen2.5_7b"]["cloud_cost_per_query"],
            "avg_input_tokens": single_summary["rag_reranker_on_qwen2.5_7b"]["avg_input_tokens"],
            "accuracy": f"{single_summary['rag_reranker_on_qwen2.5_7b']['quality']['correct']}/32",
        },
        {
            "step": "3. + Cheaper model (1.5B, rerank top-4)",
            "setup": "rag_reranker_on_qwen2.5_1.5b",
            "local_cost": single_summary["rag_reranker_on_qwen2.5_1.5b"]["local_cost_per_query"],
            "cloud_cost": single_summary["rag_reranker_on_qwen2.5_1.5b"]["cloud_cost_per_query"],
            "avg_input_tokens": single_summary["rag_reranker_on_qwen2.5_1.5b"]["avg_input_tokens"],
            "accuracy": f"{single_summary['rag_reranker_on_qwen2.5_1.5b']['quality']['correct']}/32",
        },
    ]

    # d) Per-stage cost per query (both Baseline and Technova from 4x3 conversation turns on one shared basis)
    per_stage_comparison = {
        "basis": "Per turn across 4 three-turn conversations (12 turns each, calculator turns included)",
        "baseline": {
            "source": "baseline_7b (4x3 conversation turns)",
            "local_per_stage": conv_summary["baseline_7b"]["local_per_stage_per_turn"],
            "local_total": conv_summary["baseline_7b"]["local_cost_per_turn"],
            "cloud_per_stage": conv_summary["baseline_7b"]["cloud_per_stage_per_turn"],
            "cloud_total": conv_summary["baseline_7b"]["cloud_cost_per_turn"],
        },
        "technova": {
            "source": "optimised_1.5b (4x3 conversation turns)",
            "local_per_stage": conv_summary["optimised_1.5b"]["local_per_stage_per_turn"],
            "local_total": conv_summary["optimised_1.5b"]["local_cost_per_turn"],
            "cloud_per_stage": conv_summary["optimised_1.5b"]["cloud_per_stage_per_turn"],
            "cloud_total": conv_summary["optimised_1.5b"]["cloud_cost_per_turn"],
        },
    }

    # f) Utilisation curve (5, 10, 20, 30, 40, 60, 80, 100%)
    util_points = [5, 10, 20, 30, 40, 60, 80, 100]
    b_ms = single_summary["rag_baseline_top8_qwen2.5_7b"]["avg_latency_ms"]
    t_ms = single_summary["rag_reranker_on_qwen2.5_1.5b"]["avg_latency_ms"]
    b_stage = {
        k: statistics.mean(float(r[k]) for r in single_by_setup["rag_baseline_top8_qwen2.5_7b"])
        for k in ("embedding_ms", "vector_search_ms", "rerank_ms", "context_ms", "llm_ms")
    }
    t_stage = {"embedding_ms": 0.0, "vector_search_ms": 0.0, "rerank_ms": 0.0, "context_ms": 0.0, "llm_ms": 0.0}
    utilisation_curve = []
    for pct in util_points:
        u = pct / 100.0
        utilisation_curve.append({
            "utilisation_pct": pct,
            "baseline_local": _local_cost_for_ms(b_stage, b_ms, cost_cfg, u)["total_per_query"],
            "technova_local": _local_cost_for_ms(t_stage, t_ms, cost_cfg, u)["total_per_query"],
            "baseline_cloud": single_summary["rag_baseline_top8_qwen2.5_7b"]["cloud_cost_per_query"],
            "technova_cloud": single_summary["rag_reranker_on_qwen2.5_1.5b"]["cloud_cost_per_query"],
        })

    # g) Cache experiment & calculator turn count
    det_turns = [r for r in conv_rows if r["config"] == "optimised_1.5b" and r["actual_mode"] == "deterministic"]
    cache_exp = eval_res.get("cache_experiment", {})
    cache_exp["calculator_turns_per_config"] = len(det_turns)
    cache_exp["calculator_turns_correct"] = f"{sum(1 for r in det_turns if r['manual_grade'] == '1')}/{len(det_turns)}"

    # h) Assumptions & Known limitations
    notes = cost_cfg.get("notes", {})
    assumptions = [
        f"Cloud model (estimated, accuracy not tested): {notes.get('cloud_model', 'OpenAI gpt-4o-mini')} ({notes.get('cloud_pricing_url', '')})",
        f"Machine cost (assumed): {notes.get('machine_cost_note', '80,000 INR / 36 months = 2,222.22 INR/month')}",
        f"Target utilisation (assumed): {int(util * 100)}% ({util}) over {int(seconds_per_month):,} seconds/month",
        f"Electricity (assumed): {notes.get('electricity_note', '100 W load at BESCOM 5.80 INR/kWh')}",
        f"Query volume (assumed): {cost_cfg.get('queries_per_month')} queries/month ({notes.get('queries_per_month_note', '')})",
        f"Ingestion (measured & amortised): {notes.get('ingestion_note', '')}",
    ]
    known_limitations = [
        "6 to 7 false refusals on answerable questions (7 on 7B baseline, 6 on 7B rerank-on, 4 on 1.5B Technova).",
        "Bank SMS alert question (Q19) failed in every single-turn setup.",
        "Calculator took over a topic-change follow-up in CONV4 turn 3 (matched 'that trip' with existing facts).",
        "Small 32-question / 4-conversation internal test sample; 7B baseline partly runs on CPU (16% CPU / 84% GPU) on a 6 GB GPU.",
        "Grades are AI-drafted and spot-checked.",
    ]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "currency": currency,
        "target_utilisation": util,
        "single_turn": single_summary,
        "conversations": conv_summary,
        "savings_steps": savings_steps,
        "per_stage_comparison": per_stage_comparison,
        "utilisation_curve": {
            "points": utilisation_curve,
            "baseline_break_even_util_pct": single_summary["rag_baseline_top8_qwen2.5_7b"]["break_even_utilisation_pct"],
            "technova_break_even_util_pct": single_summary["rag_reranker_on_qwen2.5_1.5b"]["break_even_utilisation_pct"],
        },
        "cache_experiment": cache_exp,
        "assumptions": assumptions,
        "known_limitations": known_limitations,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "single_turn": {k: {"tokens": v["avg_input_tokens"], "local": v["local_cost_per_query"], "cloud": v["cloud_cost_per_query"], "be_u%": v["break_even_utilisation_pct"], "quality": v["quality"]} for k, v in single_summary.items()},
        "conversations": {k: {"tokens_conv": v["total_tokens_per_conv"], "local_1000": v["local_cost_per_1000_conv"], "cloud_1000": v["cloud_cost_per_1000_conv"], "quality": v["quality"]} for k, v in conv_summary.items()},
        "savings_steps": savings_steps,
    }, indent=2))


if __name__ == "__main__":
    main()

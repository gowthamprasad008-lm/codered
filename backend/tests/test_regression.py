"""
Targeted regression tests for:
1. Complex multi-category trip (multi-rate hotel, 4-day meals, local transport + airport transfers, partial lost receipts)
2. Follow-up corrections to previously supplied amounts
3. Missing trip duration without false 1-day default
4. ₹8,100 Hyderabad example (Special Approval: No)
5. ₹12,000 claimed hotel / ₹5,000 eligible example (Special Approval: Yes)
6. Safe session reset preserving policy docs & FAISS index
"""
from pathlib import Path
import httpx

BASE_URL = "http://127.0.0.1:8000"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"


def post_chat(session_id, message, mode="optimized", role=None):
    with httpx.Client(timeout=120.0) as client:
        payload = {"session_id": session_id, "message": message, "mode": mode}
        if role is not None:
            payload["role"] = role
        r = client.post(
            f"{BASE_URL}/api/chat",
            json=payload,
        )
        r.raise_for_status()
        return r.json()


def main():
    # 1. Complex multi-category bug-report scenario
    complex_prompt = (
        "I recently travelled from Bengaluru to Hyderabad for a 4-day official business trip. "
        "I stayed in a hotel for 3 nights, with the first two nights costing ₹2,400 per night and "
        "the final night costing ₹3,200. I spent ₹950 on meals per day, ₹1,800 on local transportation, "
        "and ₹1,200 on airport transfers. I have receipts for the hotel and transportation but lost two meal receipts. "
        "Calculate my total claimed amount, the eligible reimbursement, and the amount that requires special approval."
    )
    rc = post_chat(None, complex_prompt, mode="optimized")
    facts = rc["facts"]
    calc = rc["calculation"]
    assert facts["trip_days"] == 4, f"Expected 4 days, got {facts.get('trip_days')}"
    assert facts["hotel_nights"] == 3, f"Expected 3 nights, got {facts.get('hotel_nights')}"
    assert facts["hotel_stays"] == [{"nights": 2, "rate": 2400}, {"nights": 1, "rate": 3200}]
    assert facts["meals_claimed_per_day"] == 950
    assert facts["transport_claimed_total"] == 1800
    assert facts["airport_transfer_claimed"] == 1200
    assert facts["receipts"]["hotel"] == "available"
    assert facts["receipts"]["transport"] == "available"
    assert "missing (2 lost)" in facts["receipts"]["meals"]

    hotel_row = next(b for b in calc["breakdown"] if "Hotel" in b["category"])
    meals_row = next(b for b in calc["breakdown"] if "Meals" in b["category"])
    local_row = next(b for b in calc["breakdown"] if "Local Transportation" in b["category"])

    assert hotel_row["claimed"] == 8000 and hotel_row["eligible"] == 7300
    assert meals_row["claimed"] == 3800 and meals_row["eligible"] == 3200
    assert local_row["claimed"] == 3000 and local_row["eligible"] is None
    assert calc["has_pending_transport"] is True
    assert calc["total_claimed"] == 14800
    assert calc["total_eligible"] == 10500  # 7300 hotel + 3200 meals; transport pending dates
    assert calc["special_approval_amount"] == 1300  # confirmed hotel + meals excess only
    assert calc["requires_special_approval"] is True
    assert len(calc["conditional_special_approval_reasons"]) == 1
    assert len(calc["documentation_issues"]) == 1
    assert "**Total Claimed:** ₹14,800" in rc["reply"]
    assert "**Confirmed Total Eligible:** **₹10,500**" in rc["reply"]
    print("[PASS] Complex 4-day multi-rate hotel, meals, airport transfers & partial receipts")

    # 2. Follow-up correction to previously supplied amount
    f1 = post_chat(None, "I travelled to Delhi for 3 days and spent ₹4,000 on meals with receipts.", mode="optimized")
    assert f1["facts"]["meals_claimed_total"] == 4000
    f2 = post_chat(f1["session_id"], "Actually my meals were ₹600 per day.", mode="optimized")
    assert f2["facts"].get("meals_claimed_per_day") == 600
    assert "meals_claimed_total" not in f2["facts"]
    meals_corr = next(b for b in f2["calculation"]["breakdown"] if "Meals" in b["category"])
    assert meals_corr["claimed"] == 1800 and meals_corr["eligible"] == 1800
    print("[PASS] Follow-up correction overwrote prior meal amount cleanly")

    # 3. Missing trip duration without false 1-day default
    m_no_days = post_chat(None, "I spent ₹1,800 on local transportation with receipts.", mode="optimized")
    trans_row = next(b for b in m_no_days["calculation"]["breakdown"] if "Local Transportation" in b["category"])
    assert trans_row["claimed"] == 1800
    assert trans_row["eligible"] is None, "Must not invent a 1-day cap when duration is unknown"
    assert "expense date(s)" in " ".join(m_no_days["calculation"]["missing_info"]).lower()
    print("[PASS] Missing trip duration/dates handled without false 1-day default")

    # 4. Hyderabad ₹8,100 example
    r1 = post_chat(
        None,
        "I travelled to Hyderabad for 3 days. Hotel was 2 nights at ₹2,500 per night, meals at max limit, local transport was ₹700, and I have receipts.",
        mode="optimized",
    )
    assert r1["calculation"]["total_eligible"] == 8100
    assert r1["calculation"]["total_claimed"] == 5700
    assert r1["calculation"]["requires_special_approval"] is False
    assert "**Total Claimed:** ₹5,700" in r1["reply"]
    assert "**Confirmed Total Eligible:** **₹8,100**" in r1["reply"]
    assert "**Special Approval Required (Confirmed Excess):** **No**" in r1["reply"]
    print("[PASS] Hyderabad ₹8,100 authoritative breakdown & Special Approval: No")

    # 5. Above-limit hotel example (₹6,000/night * 2 nights = ₹12,000 claimed, ₹5,000 eligible)
    r2 = post_chat(
        None,
        "I stayed in a hotel for 2 nights at ₹6,000 per night during a 3 day trip and I have receipts.",
        mode="optimized",
    )
    hotel_row2 = next(b for b in r2["calculation"]["breakdown"] if "Hotel" in b["category"])
    assert hotel_row2["claimed"] == 12000
    assert hotel_row2["eligible"] == 5000
    assert hotel_row2["exceeds_limit"] is True
    assert r2["calculation"]["requires_special_approval"] is True
    assert "Claimed: ₹12,000 | Eligible: **₹5,000**" in r2["reply"]
    assert "**Special Approval Required (Confirmed Excess):** **Yes**" in r2["reply"]
    print("[PASS] Above-limit hotel ₹12,000 claimed / ₹5,000 eligible & Special Approval: Yes")

    # 6. 5-day trip with 4 individual hotel nights + follow-up corrections
    orig_msg = (
        "Trip duration: 5 days. Hotel: Night 1: ₹2,000, Night 2: ₹2,800, Night 3: ₹3,500, Night 4: ₹2,200. "
        "Meals: ₹900/day. Local transportation: ₹3,500 total. Airport transfers: ₹1,500. "
        "Hotel receipts: all available. Meal receipts: 3 of 5 days. Transportation receipts: all available."
    )
    o_res = post_chat(None, orig_msg, mode="optimized")
    o_facts = o_res["facts"]
    o_calc = o_res["calculation"]
    assert o_facts["hotel_night_rates"] == {"1": 2000, "2": 2800, "3": 3500, "4": 2200}
    assert o_calc["total_claimed"] == 20000, f"Expected 20000, got {o_calc['total_claimed']}"
    assert o_calc["total_eligible"] == 13200  # 9200 hotel + 4000 meals; transport pending dates
    assert o_calc["has_pending_transport"] is True
    assert "expense date(s) for local transportation and airport transfers" in o_calc["missing_info"]
    assert o_facts["receipts"]["meals"] == {"available_days": 3, "total_days": 5, "missing_days": 2}

    rev_msg = "Third hotel night changed from ₹3,500 to ₹3,200. Meals changed from ₹900/day to ₹750/day."
    r_res = post_chat(o_res["session_id"], rev_msg, mode="optimized")
    r_facts = r_res["facts"]
    r_calc = r_res["calculation"]
    assert r_facts["hotel_night_rates"] == {"1": 2000, "2": 2800, "3": 3200, "4": 2200}
    assert r_facts["meals_claimed_per_day"] == 750
    assert r_calc["total_claimed"] == 18950, f"Expected 18950, got {r_calc['total_claimed']}"
    assert r_calc["total_eligible"] == 12950  # 9200 hotel + 3750 meals; transport pending dates
    assert r_facts["receipts"]["meals"] == {"available_days": 3, "total_days": 5, "missing_days": 2}
    assert r_calc["requires_special_approval"] is True
    assert "**Total Claimed:** ₹18,950" in r_res["reply"]
    assert "**Confirmed Total Eligible:** **₹12,950**" in r_res["reply"]
    print("[PASS] 5-day 4-night hotel + follow-up corrections (₹20,000 -> ₹18,950 claimed)")

    # 7. Complex 6-day mixed-rate hotel, multi-range meals, local cab + airport transfers, 4/6 meal receipts
    six_day_msg = (
        "Hotel:\n"
        "- Night 1: ₹2,200\n"
        "- Night 2: ₹2,800\n"
        "- Night 3: ₹3,100\n"
        "- Night 4: ₹2,400\n"
        "- Night 5: ₹3,000\n\n"
        "Meals:\n"
        "- Days 1–2: ₹750/day\n"
        "- Days 3–6: ₹950/day\n\n"
        "Transportation:\n"
        "- Local cab expenses: ₹4,200\n"
        "- Airport transfers: ₹1,800\n\n"
        "Documentation:\n"
        "- All hotel invoices available.\n"
        "- Meal receipts available for 4 of 6 days.\n"
        "- All transportation receipts available."
    )
    s_res = post_chat(None, six_day_msg, mode="optimized")
    sf = s_res["facts"]
    sc = s_res["calculation"]
    assert sf["hotel_night_rates"] == {"1": 2200, "2": 2800, "3": 3100, "4": 2400, "5": 3000}
    assert sf["meals_by_day"] == {"1-2": 750, "3-6": 950}
    assert sf["transport_claimed_total"] == 4200
    assert sf["airport_transfer_claimed"] == 1800
    assert sf["trip_days"] == 6
    assert sf["receipts"] == {
        "hotel": "available",
        "meals": {"available_days": 4, "total_days": 6, "missing_days": 2},
        "transport": "available",
    }
    h_row = next(b for b in sc["breakdown"] if "Hotel" in b["category"])
    m_row = next(b for b in sc["breakdown"] if "Meals" in b["category"])
    assert h_row["claimed"] == 13500 and h_row["eligible"] == 12100
    assert m_row["claimed"] == 5300 and m_row["eligible"] == 4700
    assert sc["total_claimed"] == 24800
    assert sc["total_eligible"] == 16800  # 12100 hotel + 4700 meals; transport pending dates
    assert sc["has_pending_transport"] is True
    assert sc["special_approval_amount"] == 2000  # 1400 hotel + 600 meals confirmed excess only
    assert "your **Total Claimed** is ₹24,800" in s_res["reply"]
    assert "expense date(s) for local transportation and airport transfers" in sc["missing_info"]
    print("[PASS] 6-day mixed-rate hotel, 2-range meals, cab+airport, 4/6 receipts & deterministic intro")

    # 8. Date-aware combined transport tests (POL-TRN-003 §3.2)
    # 8a. Both expenses on the same day -> combined ₹1,300 -> ₹1,000 eligible, ₹300 excess
    t8a = post_chat(None, "On Day 1 local cab was ₹600 and on Day 1 airport transfer was ₹700, with receipts.", mode="optimized")
    c8a = t8a["calculation"]
    assert c8a["total_claimed"] == 1300 and c8a["total_eligible"] == 1000
    assert c8a["requires_special_approval"] is True and c8a["special_approval_amount"] == 300
    print("[PASS] Combined transport same day (₹600 + ₹700 -> ₹1,000 elig, ₹300 excess)")

    # 8b. Expenses on separate days -> Day 1 ₹700 + Day 2 ₹600 -> ₹1,300 eligible, ₹0 excess
    t8b = post_chat(None, "On Day 1 airport transfer was ₹700 and on Day 2 local cab was ₹600, with receipts.", mode="optimized")
    c8b = t8b["calculation"]
    assert c8b["total_claimed"] == 1300 and c8b["total_eligible"] == 1300
    assert c8b["requires_special_approval"] is False and c8b["special_approval_amount"] == 0
    print("[PASS] Combined transport separate days (₹700 + ₹600 -> ₹1,300 elig, ₹0 excess)")

    # 8c. Spread across multiple days -> Day 1 ₹900, Day 2 ₹1,200, Day 3 ₹800 -> ₹2,700 elig, ₹200 excess
    t8c = post_chat(None, "On Day 1 cab was ₹900, on Day 2 airport transfer was ₹1,200, and on Day 3 cab was ₹800, with receipts.", mode="optimized")
    c8c = t8c["calculation"]
    assert c8c["total_claimed"] == 2900 and c8c["total_eligible"] == 2700
    assert c8c["requires_special_approval"] is True and c8c["special_approval_amount"] == 200
    print("[PASS] Combined transport multi-day spread (₹2,900 -> ₹2,700 elig, ₹200 excess)")

    # 8d. Missing expense dates (> ₹1,000) -> pending, no unverified eligibility or excess
    t8d = post_chat(None, "Local cab was ₹4,200 and airport transfers were ₹1,800 with receipts.", mode="optimized")
    c8d = t8d["calculation"]
    assert c8d["total_claimed"] == 6000 and c8d["total_eligible"] == 0
    assert c8d["has_pending_transport"] is True
    assert c8d["requires_special_approval"] is False and c8d["special_approval_amount"] == 0
    assert len(c8d["conditional_special_approval_reasons"]) == 1
    print("[PASS] Missing transport dates marked pending without unverified excess")

    # 8e. Combined expenses exactly at daily cap -> Day 1 cab ₹400 + Day 1 airport ₹600 = ₹1,000 elig
    t8e = post_chat(None, "On Day 1 local cab was ₹400 and on Day 1 airport transfer was ₹600, with receipts.", mode="optimized")
    c8e = t8e["calculation"]
    assert c8e["total_claimed"] == 1000 and c8e["total_eligible"] == 1000
    assert c8e["requires_special_approval"] is False and c8e["special_approval_amount"] == 0
    print("[PASS] Combined transport exactly at ₹1,000/day cap")

    # 9. Session reset preserves policies and FAISS index
    with httpx.Client(timeout=10.0) as client:
        res = client.post(f"{BASE_URL}/api/sessions/clear")
        res.raise_for_status()
        assert res.json()["status"] == "cleared"
        sessions = client.get(f"{BASE_URL}/api/sessions").json()
        assert len(sessions) == 0

    assert (DATA_DIR / "faiss.index").exists()
    assert (DATA_DIR / "chunks.json").exists()
    assert len(list(POLICIES_DIR.glob("*.md"))) == 4
    print("[PASS] Session reset cleared conversations while preserving policies & FAISS index")

    # 10. Semantic cache isolation across roles (full-time vs intern) and policy versions (1.0 vs 2.0)
    with httpx.Client(timeout=10.0) as client:
        client.post(f"{BASE_URL}/api/cache/clear").raise_for_status()
    q_meal = "What is the daily meal reimbursement limit?"
    ft1 = post_chat(None, q_meal, mode="optimized", role="full-time")
    assert ft1["metrics"]["cache_status"] == "miss"
    assert "800" in ft1["reply"]
    ft2 = post_chat(None, q_meal, mode="optimized", role="full-time")
    assert ft2["metrics"]["cache_status"] == "hit"
    assert "800" in ft2["reply"]

    intern1 = post_chat(None, q_meal, mode="optimized", role="intern")
    assert intern1["metrics"]["cache_status"] == "miss", "Cache must NOT cross from full-time to intern"
    assert "400" in intern1["reply"] and "800" not in intern1["reply"]
    intern2 = post_chat(None, q_meal, mode="optimized", role="intern")
    assert intern2["metrics"]["cache_status"] == "hit"
    assert "400" in intern2["reply"]

    # Direct version-isolation check against _search_semantic_cache (1.0 vs 2.0)
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import main as app_main, rag as app_rag
    q_vec = app_rag.embed_query(q_meal)[0].tolist()
    assert app_main._search_semantic_cache(q_vec, "1.0", role="full-time") is None, "v2.0 cache must not hit for v1.0"
    assert app_main._search_semantic_cache(q_vec, "2.0", role="full-time") is not None
    print("[PASS] Semantic cache isolated by role (full-time vs intern) and policy_version (1.0 vs 2.0)")

    # 11. Outdated-version guard (Q28) and grounding validation
    q28_res = post_chat(None, "What was the daily meal limit in policy version 0.8?", mode="baseline", role="full-time")
    assert q28_res["metrics"]["token_source"] == "refusal_inactive_version"
    assert "800" not in q28_res["reply"]
    sample_chunks = [{"policy_id": "POL-TRV-001", "text": "Maximum reimbursable limit: ₹2,500 per night."}]
    assert app_main._validate_llm_grounding("Limit is ₹2,500 [POL-TRV-001].", sample_chunks)[0] is True
    assert app_main._validate_llm_grounding("Limit is ₹9,999 [POL-TRV-001].", sample_chunks)[0] is False
    assert app_main._validate_llm_grounding("Per [POL-XYZ-999], limit is ₹2,500.", sample_chunks)[0] is False
    print("[PASS] Outdated-version guard (v0.8 refused) and citation/amount grounding validation")


if __name__ == "__main__":
    main()

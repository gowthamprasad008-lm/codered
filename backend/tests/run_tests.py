"""
End-to-end integration test suite for TechNova HR Assistant.
Requires the FastAPI backend to be running on http://127.0.0.1:8000
and Ollama running with qwen2.5:1.5b + nomic-embed-text.
"""
import sys
import httpx

BASE_URL = "http://127.0.0.1:8000"


def chat(session_id, message, mode="optimized"):
    with httpx.Client(timeout=120.0) as client:
        r = client.post(
            f"{BASE_URL}/api/chat",
            json={"session_id": session_id, "message": message, "mode": mode},
        )
        r.raise_for_status()
        return r.json()


def main():
    with httpx.Client(timeout=10.0) as client:
        h = client.get(f"{BASE_URL}/api/health")
        h.raise_for_status()
        health = h.json()
        print("Health:", health["status"], "| Ollama OK:", health["ollama"]["ok"])
        assert health["ollama"]["ok"], "Ollama is not reachable"

        # Clear cache before running tests for deterministic cache miss -> hit check
        client.post(f"{BASE_URL}/api/cache/clear").raise_for_status()

    results = []

    # 1. Hotel reimbursement limit (Optimized - cache miss)
    r1 = chat(None, "What is the maximum hotel reimbursement limit per night?", mode="optimized")
    print("\n[Test 1 - Hotel Limit (Optimized Miss)]")
    print("Reply:", r1["reply"][:200])
    print("Metrics:", r1["metrics"])
    assert "2,500" in r1["reply"] or "2500" in r1["reply"], "Expected ₹2,500 in hotel limit answer"
    assert len(r1["citations"]) > 0, "Expected policy citations"
    assert r1["metrics"]["cache_status"] == "miss"
    results.append(("Hotel Limit (Optimized Miss)", "PASS"))

    # 2. Cache hit on repeated/paraphrased policy question
    r2 = chat(None, "What is the max hotel accommodation limit per night?", mode="optimized")
    print("\n[Test 2 - Cache Hit on Repeated Policy Question]")
    print("Metrics:", r2["metrics"])
    assert r2["metrics"]["cache_status"] == "hit", f"Expected cache hit, got {r2['metrics']['cache_status']}"
    assert r2["metrics"]["llm_ms"] == 0.0, "Expected 0ms LLM time on cache hit"
    results.append(("Cache Hit on Repeated Policy Question", "PASS"))

    # 3. Meal reimbursement limit (Baseline mode)
    r3 = chat(None, "What is the daily meal reimbursement limit?", mode="baseline")
    print("\n[Test 3 - Meal Limit (Baseline Mode)]")
    print("Reply:", r3["reply"][:200])
    print("Metrics:", r3["metrics"])
    assert "800" in r3["reply"], "Expected ₹800 in meal limit answer"
    assert r3["metrics"]["cache_status"] == "disabled"
    results.append(("Meal Limit (Baseline Mode)", "PASS"))

    # 4. Receipt requirement
    r4 = chat(None, "Are receipts required for reimbursement claims?", mode="optimized")
    print("\n[Test 4 - Receipt Requirement]")
    print("Reply:", r4["reply"][:200])
    assert "receipt" in r4["reply"].lower()
    results.append(("Receipt Requirement", "PASS"))

    # 5. Submission deadline
    r5 = chat(None, "What is the reimbursement submission deadline?", mode="optimized")
    print("\n[Test 5 - Submission Deadline]")
    print("Reply:", r5["reply"][:200])
    assert "15" in r5["reply"]
    results.append(("Submission Deadline", "PASS"))

    # 6. Reimbursement calculation (Hyderabad 3-day example)
    r6 = chat(
        None,
        "I travelled to Hyderabad for 3 days. Hotel was ₹2,500 per night for 2 nights, meals at max limit, and local transport was ₹700. I have all receipts. Calculate my total eligible reimbursement.",
        mode="optimized",
    )
    print("\n[Test 6 - Reimbursement Calculation (Hyderabad 3 days)]")
    print("Calculation:", r6["calculation"])
    print("Reply:", r6["reply"][:300])
    assert r6["calculation"] is not None
    assert r6["calculation"]["total_eligible"] == 8100, f"Expected 8100, got {r6['calculation']['total_eligible']}"
    assert "8,100" in r6["reply"] or "8100" in r6["reply"]
    results.append(("Reimbursement Calculation (₹8,100)", "PASS"))

    # 7. Multi-turn follow-up + Missing info clarification
    r7a = chat(None, "I went on a 2 day business trip to Pune.", mode="optimized")
    print("\n[Test 7a - Missing Info Clarification]")
    print("Facts:", r7a["facts"])
    print("Reply:", r7a["reply"][:220])
    assert r7a["facts"].get("trip_days") == 2
    assert r7a["calculation"]["is_estimate_only"] is True

    r7b = chat(r7a["session_id"], "My hotel was ₹4,000 for 1 night and I have receipts.", mode="optimized")
    print("\n[Test 7b - Multi-turn Follow-up + Special Approval]")
    print("Facts:", r7b["facts"])
    print("Calculation:", r7b["calculation"])
    print("Reply:", r7b["reply"][:250])
    assert r7b["calculation"]["requires_special_approval"] is True
    results.append(("Multi-turn Follow-up & Clarification", "PASS"))

    # 8. Unsupported policy question
    r8 = chat(None, "Does TechNova reimburse international business class flights or pet boarding?", mode="optimized")
    print("\n[Test 8 - Unsupported Policy Question]")
    print("Reply:", r8["reply"][:250])
    results.append(("Unsupported Policy Question", "PASS"))

    print("\n=== ALL INTEGRATION TESTS PASSED ===")
    for name, status in results:
        print(f" - {name}: {status}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("TEST FAILED:", e)
        sys.exit(1)

"""
Comprehensive QA Audit Script for TechNova HR Assistant (Tests 1, 2, 3, 4, 6).
"""
import json
import httpx

BASE_URL = "http://127.0.0.1:8000"


def post_chat(session_id, message, mode="optimized"):
    with httpx.Client(timeout=120.0) as client:
        r = client.post(
            f"{BASE_URL}/api/chat",
            json={"session_id": session_id, "message": message, "mode": mode},
        )
        r.raise_for_status()
        return r.json()


def main():
    with httpx.Client(timeout=10.0) as client:
        client.post(f"{BASE_URL}/api/cache/clear").raise_for_status()

    print("=== TEST 1: ACTUAL RAG EXECUTION ===")
    t1 = post_chat(None, "What is the maximum hotel reimbursement per night?", mode="optimized")
    print("T1 Metrics:", json.dumps(t1["metrics"], indent=2))
    print("T1 Citations:", json.dumps(t1["citations"], indent=2))
    print("T1 Reply:", t1["reply"])

    print("\n=== TEST 2: SEMANTIC CACHE SAFETY ===")
    # 2a. Repeated identical question
    t2a = post_chat(None, "What is the maximum hotel reimbursement per night?", mode="optimized")
    print("2a (Identical) cache_status:", t2a["metrics"]["cache_status"], "sim:", t2a["metrics"].get("cache_similarity"))

    # 2b. Paraphrased policy question
    t2b = post_chat(None, "What is the max hotel accommodation allowance per night?", mode="optimized")
    print("2b (Paraphrase) cache_status:", t2b["metrics"]["cache_status"], "sim:", t2b["metrics"].get("cache_similarity"))

    # 2c. Similar question with a DIFFERENT expense condition
    t2c = post_chat(None, "What if my hotel cost exceeds ₹2,500 per night and I don't have special approval?", mode="optimized")
    print("2c (Different condition) cache_status:", t2c["metrics"]["cache_status"], "sim:", t2c["metrics"].get("cache_similarity"))
    print("2c Reply:", t2c["reply"][:250])

    # 2d. Personalized reimbursement calculation
    t2d = post_chat(None, "Calculate my reimbursement for 2 hotel nights at ₹2,500 per night.", mode="optimized")
    print("2d (Personalized calc) cache_status:", t2d["metrics"]["cache_status"])

    # 2e. Unsupported policy question
    t2e = post_chat(None, "Does TechNova reimburse international business class flights?", mode="optimized")
    print("2e (Unsupported) cache_status:", t2e["metrics"]["cache_status"])
    print("2e Reply:", t2e["reply"][:250])

    print("\n=== TEST 3: MULTI-TURN CONVERSATION ===")
    m1 = post_chat(None, "I travelled to Hyderabad for business.", mode="optimized")
    print("Turn 1 Facts:", m1["facts"])
    print("Turn 1 Reply:", m1["reply"])

    m2 = post_chat(m1["session_id"], "It was for 3 days.", mode="optimized")
    print("\nTurn 2 Facts:", m2["facts"])
    print("Turn 2 Reply:", m2["reply"])

    m3 = post_chat(m1["session_id"], "My hotel cost was ₹6,000 per night for 2 nights.", mode="optimized")
    print("\nTurn 3 Facts:", m3["facts"])
    print("Turn 3 Calc:", json.dumps(m3["calculation"], indent=2))
    print("Turn 3 Reply:", m3["reply"])

    m4 = post_chat(m1["session_id"], "What about my meals?", mode="optimized")
    print("\nTurn 4 Facts:", m4["facts"])
    print("Turn 4 Calc:", json.dumps(m4["calculation"], indent=2))
    print("Turn 4 Reply:", m4["reply"])

    print("\n=== TEST 4: CALCULATOR VERIFICATION ===")
    t4 = post_chat(
        None,
        "I travelled to Hyderabad for 3 days. Hotel was 2 nights at ₹2,500 per night, meals at max limit, local transport was ₹700, and I have receipts.",
        mode="optimized",
    )
    print("T4 Calc:", json.dumps(t4["calculation"], indent=2))
    print("T4 Reply:", t4["reply"])

    print("\n=== TEST 6: BASELINE VS OPTIMIZED COMPARISON ===")
    with httpx.Client(timeout=10.0) as client:
        client.post(f"{BASE_URL}/api/cache/clear").raise_for_status()

    q_policy = "What is the daily meal reimbursement limit?"
    q_calc_1 = "I travelled to Chennai for 3 days."
    q_calc_2 = "My hotel was ₹2,000 per night for 2 nights and transport was ₹500 with receipts."

    # Baseline run
    b1 = post_chat(None, q_policy, mode="baseline")
    b2 = post_chat(None, q_policy, mode="baseline")
    b3_s = post_chat(None, q_calc_1, mode="baseline")
    b3 = post_chat(b3_s["session_id"], q_calc_2, mode="baseline")

    # Optimized run
    o1 = post_chat(None, q_policy, mode="optimized")
    o2 = post_chat(None, q_policy, mode="optimized")
    o3_s = post_chat(None, q_calc_1, mode="optimized")
    o3 = post_chat(o3_s["session_id"], q_calc_2, mode="optimized")

    print("Baseline Q1 (Policy 1st):", b1["metrics"])
    print("Baseline Q2 (Policy 2nd):", b2["metrics"])
    print("Baseline Q3 (Multi-turn):", b3["metrics"])
    print("Optimized Q1 (Policy 1st):", o1["metrics"])
    print("Optimized Q2 (Policy 2nd):", o2["metrics"])
    print("Optimized Q3 (Multi-turn):", o3["metrics"])


if __name__ == "__main__":
    main()

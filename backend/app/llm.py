import time
from typing import Any

import httpx

from .config import LLM_MODEL, OLLAMA_BASE_URL, OLLAMA_NUM_CTX


def check_ollama_health() -> dict[str, Any]:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{OLLAMA_BASE_URL}/api/tags")
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "models": []}


def generate_response(
    system_prompt: str,
    context_messages: list[dict[str, str]],
    user_message: str,
) -> dict[str, Any]:
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(context_messages)
    messages.append({"role": "user", "content": user_message})

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": LLM_MODEL,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_ctx": OLLAMA_NUM_CTX,
                    },
                },
            )
            if resp.status_code == 404:
                raise RuntimeError(
                    f"Local model '{LLM_MODEL}' not found in Ollama. Run: ollama pull {LLM_MODEL}"
                )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError as exc:
        raise RuntimeError(
            "Cannot connect to local Ollama server at 127.0.0.1:11434. Ensure Ollama is running."
        ) from exc

    llm_ms = (time.perf_counter() - t0) * 1000.0
    content = data.get("message", {}).get("content", "").strip()
    prompt_tokens = data.get("prompt_eval_count")
    output_tokens = data.get("eval_count")

    # Fallback token estimate only if Ollama didn't return counts
    token_source = "ollama"
    if prompt_tokens is None or output_tokens is None:
        token_source = "estimated"
        total_chars = sum(len(m["content"]) for m in messages)
        prompt_tokens = prompt_tokens or max(1, total_chars // 4)
        output_tokens = output_tokens or max(1, len(content) // 4)

    return {
        "content": content,
        "llm_ms": round(llm_ms, 2),
        "prompt_tokens": int(prompt_tokens),
        "output_tokens": int(output_tokens),
        "token_source": token_source,
    }

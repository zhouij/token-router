"""Quick test for the token-router proxy.

Usage:
    python test.py                          # test all models
    python test.py --model claude-sonnet    # test a specific model
"""

import json
import time
import os
import sys
import requests

PROXY = os.environ.get("LITELLM_PROXY", "http://localhost:4000")
MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "sk-master-key-change-me")

HEADERS = {
    "Authorization": f"Bearer {MASTER_KEY}",
    "Content-Type": "application/json",
}


def check_health():
    r = requests.get(f"{PROXY}/health", timeout=5)
    return r.status_code == 200, r.json()


def list_models():
    r = requests.get(f"{PROXY}/v1/models", headers=HEADERS, timeout=10)
    data = r.json()
    return [m["id"] for m in data.get("data", [])]


def chat_stream(model: str, prompt: str, max_tokens: int = 256):
    """Stream a chat completion and measure throughput."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
    }

    start = time.time()
    ttft = None
    tokens = 0

    with requests.post(
        f"{PROXY}/v1/chat/completions",
        headers=HEADERS,
        json=payload,
        stream=True,
        timeout=120,
    ) as r:
        for line in r.iter_lines():
            if not line or line == b"data: [DONE]":
                continue
            if line.startswith(b"data: "):
                data = json.loads(line[6:])
                choices = data.get("choices", [])
                if choices and choices[0].get("delta", {}).get("content"):
                    if ttft is None:
                        ttft = time.time() - start
                    tokens += 1

    elapsed = time.time() - start
    gen_time = elapsed - (ttft or 0)

    return {
        "model": model,
        "tokens": tokens,
        "ttft_ms": round((ttft or 0) * 1000),
        "total_ms": round(elapsed * 1000),
        "tps": round(tokens / gen_time, 1) if ttft and gen_time > 0 else 0,
    }


if __name__ == "__main__":
    # Health check
    ok, info = check_health()
    if not ok:
        print(f"Proxy not reachable at {PROXY}")
        sys.exit(1)
    print(f"Proxy healthy — {info.get('litellm_version', 'unknown version')}")

    # Models
    models = list_models()
    if not models:
        print("No models configured. Check your config and API keys.")
        sys.exit(1)

    target = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--model" else None
    if target:
        models = [target]

    print(f"\n{'Model':<24} {'Tokens':>7} {'TTFT':>7} {'Total':>8} {'tok/s':>7}")
    print("-" * 58)

    prompt = (
        "Explain the CAP theorem in distributed systems. "
        "Cover consistency, availability, partition tolerance, and the tradeoffs. Be thorough."
    )

    for model in models:
        result = chat_stream(model, prompt, max_tokens=256)
        print(
            f"{result['model']:<24} {result['tokens']:>6}  {result['ttft_ms']:>4}ms"
            f"  {result['total_ms']:>5}ms  {result['tps']:>5.1f}"
        )

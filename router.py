"""Content-based LLM router.

Classifies requests and routes to the right backend:
  - planning / architecture / analysis → cloud (DeepSeek, Claude)
  - implementation / code-gen / refactoring → local 3090 (Qwen)
"""

import os
import json
import time
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn

app = FastAPI(title="token-router")

LITELLM_URL = os.environ.get("LITELLM_URL", "http://litellm:4000")
MASTER_KEY = os.environ.get("LITELLM_MASTER_KEY", "sk-master-key-change-me")

# Classification rules: (keywords, target_model)
PLANNING_KW = [
    "plan", "design", "architect", "how should i", "what's the best",
    "explain", "review", "analyze", "evaluate", "compare", "tradeoff",
    "recommend", "suggest", "propose", "approach", "strategy",
    "should we", "which is better", "pros and cons", "think through",
    "before we", "first step", "high level", "overview", "roadmap",
]

IMPL_KW = [
    "write", "implement", "code", "fix", "refactor", "add", "create",
    "build", "change", "modify", "update", "remove", "delete",
    "rename", "move", "extract", "rewrite", "patch", "apply",
    "generate", "scaffold", "function", "class", "method",
    "component", "endpoint", "route", "handler", "middleware",
    "migrate", "schema", "type", "interface", "struct",
]

ROUTES = {
    "planning": os.environ.get("PLANNING_MODEL", "deepseek-chat"),
    "implementation": os.environ.get("IMPL_MODEL", "qwen3.6-coder"),
    "default": os.environ.get("DEFAULT_MODEL", "deepseek-chat"),
}


def classify(messages: list[dict]) -> str:
    """Classify the conversation as planning or implementation."""
    # Combine the last user message + system prompt for classification
    text = " ".join(
        m.get("content", "") or ""
        for m in messages
        if m.get("role") in ("user", "system")
    ).lower()

    planning_score = sum(1 for kw in PLANNING_KW if kw in text)
    impl_score = sum(1 for kw in IMPL_KW if kw in text)

    if planning_score > impl_score:
        return "planning"
    elif impl_score > planning_score:
        return "implementation"
    return "default"


@app.get("/health")
async def health():
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{LITELLM_URL}/health", timeout=10)
    return {"status": "ok", "litellm": r.status_code == 200}


@app.get("/v1/models")
async def list_models():
    async with httpx.AsyncClient() as client:
        r = await client.get(
            f"{LITELLM_URL}/v1/models",
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
            timeout=10,
        )
    return r.json()


async def proxy_stream(litellm_payload: dict):
    """Stream from LiteLLM and pass through SSE chunks."""
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST",
            f"{LITELLM_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {MASTER_KEY}",
                "Content-Type": "application/json",
            },
            json=litellm_payload,
            timeout=300,
        ) as r:
            if r.status_code != 200:
                body = await r.aread()
                raise HTTPException(status_code=r.status_code, detail=body.decode())
            async for chunk in r.aiter_bytes():
                yield chunk


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    model = body.get("model")

    # If the client explicitly picks a model, pass through directly
    if model and model not in ("auto", "router"):
        target_model = model
    else:
        category = classify(messages)
        target_model = ROUTES[category]

    payload = {**body, "model": target_model}

    if body.get("stream"):
        return StreamingResponse(
            proxy_stream(payload),
            media_type="text/event-stream",
            headers={"X-Routed-To": target_model},
        )
    else:
        async with httpx.AsyncClient() as client:
            r = await client.post(
                f"{LITELLM_URL}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {MASTER_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=300,
            )
        response = JSONResponse(content=r.json(), status_code=r.status_code)
        response.headers["X-Routed-To"] = target_model
        return response


@app.post("/v1/chat/completions/debug")
async def debug_route(request: Request):
    """Test endpoint: shows classification without calling the model."""
    body = await request.json()
    messages = body.get("messages", [])
    category = classify(messages)
    return {
        "category": category,
        "routed_to": ROUTES[category],
        "planning_model": ROUTES["planning"],
        "impl_model": ROUTES["implementation"],
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=4001)

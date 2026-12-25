"""Offline stand-in for an OpenAI-compatible server. Deterministic, no model, no key.

Run: uvicorn finops_loop.mock_llm:app --port 8101
Token counts are word counts, so they are only good for wiring tests, not for cost claims.
"""

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, JsonValue

app = FastAPI(title="mock-llm")


class MockRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, JsonValue]]


@app.post("/v1/chat/completions")
async def chat(body: MockRequest) -> dict[str, JsonValue]:
    prompt_tokens = sum(len(str(m.get("content") or "").split()) for m in body.messages)
    text = f"mock reply from {body.model} to {len(body.messages)} messages"
    completion_tokens = len(text.split())
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": body.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }

"""OpenAI-compatible proxy that puts every LLM call of a task behind the governor."""

import asyncio
import hashlib
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from finops_loop.detector import MiniLMEmbedder
from finops_loop.governor import Governor
from finops_loop.logs import configure_logging
from finops_loop.models import BreakerState, Decision, Price, Reason, Route, Settings, Step, TaskId, TaskSnapshot, Usage

log = logging.getLogger("finops_loop.api")

FREE = Price(input_usd_per_mtok=0, output_usd_per_mtok=0)
# Neither status is retried automatically by the OpenAI SDKs, unlike 409, 429 and 5xx.
DENY_STATUS = {Reason.BUDGET: 402, Reason.LOOP: 423, Reason.PROBE_IN_FLIGHT: 423}


class ChatRequest(BaseModel):
    """Only the fields the governor needs; everything else is passed through untouched."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict[str, JsonValue]] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    n: int = Field(default=1, ge=1)
    stream: Literal[False] | None = None  # streamed replies are rejected: usage could be lost


class _ReportedUsage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class _Reply(BaseModel):
    usage: _ReportedUsage


def _text(content: JsonValue) -> str:
    return content if isinstance(content, str) else json.dumps(content, sort_keys=True)


def _is_text_only(messages: list[dict[str, JsonValue]]) -> bool:
    parts = [p for m in messages if isinstance(content := m.get("content"), list) for p in content]
    return all(p.get("type") in ("text", "refusal") for p in parts if isinstance(p, dict))


def step_from_messages(task_id: str, messages: list[dict[str, JsonValue]]) -> Step:
    """Turn the newest group of tool calls and their results into one step."""
    request_hash = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
    last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    calls = messages[last].get("tool_calls") if last >= 0 else None
    results = [_text(m.get("content")) for m in messages[last + 1 :] if m.get("role") == "tool"]
    if not isinstance(calls, list) or not results:
        return Step(task_id=task_id, request_hash=request_hash)
    names: list[str] = []
    args: list[JsonValue] = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        name, raw = str(function.get("name")), function.get("arguments")
        try:
            parsed: JsonValue = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            parsed = raw
        names.append(name)
        args.append([name, parsed] if len(calls) > 1 else parsed)
    return Step(
        task_id=task_id,
        tool="+".join(sorted(set(names))),
        args=args,
        observation="\n".join(results),
        request_hash=request_hash,
    )


def create_app(settings: Settings, governor: Governor, http: httpx.AsyncClient) -> FastAPI:
    app = FastAPI(title="FinOps-Loop")

    @app.exception_handler(RedisError)
    async def redis_down(_: Request, exc: Exception) -> JSONResponse:
        # Fail closed: without the ledger no spend can be bounded.
        log.error("redis_unavailable", extra={"data": {"error": type(exc).__name__}})
        return JSONResponse({"error": {"type": "governor_unavailable", "message": "budget store is down"}}, 503)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/tasks/{task_id}")
    async def task(task_id: TaskId) -> TaskSnapshot:
        snapshot = await governor.snapshot(task_id)
        if snapshot is None:
            raise HTTPException(404, "unknown task_id")
        return snapshot

    @app.post("/v1/chat/completions")
    async def chat(
        body: ChatRequest,
        x_task_id: Annotated[TaskId, Header()],
        authorization: Annotated[str | None, Header()] = None,
    ) -> Response:
        price = settings.prices.get(body.model)
        if price is None:
            raise HTTPException(400, f"no price configured for model {body.model!r} (FINOPS_PRICES)")
        if not _is_text_only(body.messages):
            raise HTTPException(400, "only text input is supported: the cost of images, audio and files cannot be bounded")
        payload = body.model_dump(exclude_unset=True)
        max_output = max(body.max_completion_tokens or 0, body.max_tokens or 0)
        if not max_output:
            max_output = payload["max_tokens"] = settings.default_max_output_tokens
        # No tokenizer is assumed. A token is at least one byte, and digits really do run at one each.
        try:
            input_bound = len(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode())
            step = step_from_messages(x_task_id, body.messages)
        except (ValueError, RecursionError) as exc:  # NaN, broken Unicode, absurdly nested or long values
            raise HTTPException(400, "request contains JSON that cannot be processed") from exc
        worst_case = price.usage(input_bound, max_output * body.n)

        decision = await governor.authorize(step, worst_case)
        headers: dict[str, str] = {
            "x-finops-route": decision.route,
            "x-finops-state": decision.state,
            "x-finops-reason": decision.reason,
        }
        if decision.route is Route.DENY:
            error = {"type": decision.reason, "message": f"task {x_task_id} refused: {decision.reason}"}
            return JSONResponse({"error": error}, DENY_STATUS[decision.reason], headers)

        actual = worst_case  # what is charged if the outcome is never learned, e.g. a timeout
        try:
            reply: httpx.Response | None = None
            if decision.route is Route.LOCAL:
                reply = await _call_local(payload, max_output, decision)
                if reply is not None:
                    actual = _usage(reply, FREE, worst_case)
                elif decision.state is BreakerState.HALF_OPEN:
                    actual = Usage(cost_nano_usd=0, tokens=0)
                    raise HTTPException(502, "local model unavailable; a tripped task is never sent to the paid model")
                else:
                    headers["x-finops-route"] = "primary_fallback"
            if reply is None:
                try:
                    auth = {"authorization": authorization} if authorization else {}
                    reply = await http.post(f"{settings.primary_url}/v1/chat/completions", json=payload, headers=auth)
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                    actual = Usage(cost_nano_usd=0, tokens=0)  # never reached the provider
                    raise HTTPException(502, "primary model unreachable") from exc
                except httpx.HTTPError as exc:
                    raise HTTPException(504, f"primary model failed: {type(exc).__name__}") from exc
                actual = _usage(reply, price, worst_case)
        finally:
            try:
                await asyncio.shield(governor.settle(decision, actual))
            except RedisError as exc:
                # The reply is already paid for, so return it. The reservation is charged when it expires.
                log.error("settle_failed", extra={"data": {"task_id": x_task_id, "error": type(exc).__name__}})
        if "retry-after" in reply.headers:
            headers["retry-after"] = reply.headers["retry-after"]
        return Response(reply.content, reply.status_code, headers, reply.headers.get("content-type"))

    async def _call_local(payload: dict[str, JsonValue], max_output: int, decision: Decision) -> httpx.Response | None:
        """The local reply, or None if it failed. The caller's API key is not sent here."""
        local = {k: v for k, v in payload.items() if k != "max_completion_tokens"}
        local |= {"model": settings.local_model, "max_tokens": max_output}
        try:
            reply = await http.post(f"{settings.local_url}/v1/chat/completions", json=local)
            reply.raise_for_status()
        except httpx.HTTPError as exc:
            log.warning("local_failed", extra={"data": {"task_id": decision.task_id, "error": type(exc).__name__}})
            return None
        return reply

    return app


def _usage(reply: httpx.Response, price: Price, worst_case: Usage) -> Usage:
    if reply.status_code == 504:  # a gateway gave up waiting; the model may have run and been billed
        return worst_case
    if reply.is_error:
        return Usage(cost_nano_usd=0, tokens=0)
    try:
        used = _Reply.model_validate_json(reply.content).usage
    except ValidationError:
        # No usage reported: charge the reserved tokens at this route's price.
        return worst_case if price is not FREE else Usage(cost_nano_usd=0, tokens=worst_case.tokens)
    return price.usage(used.prompt_tokens, used.completion_tokens)


def build() -> FastAPI:
    """Entry point: uvicorn finops_loop.api:build --factory"""
    configure_logging()
    settings = Settings()
    redis: Redis = Redis.from_url(settings.redis_url)
    http = httpx.AsyncClient(
        timeout=settings.request_timeout_s,
        limits=httpx.Limits(max_connections=None),  # a slow local model must not block paid calls
    )
    app = create_app(settings, Governor(redis, MiniLMEmbedder(settings.embedding_model), settings.policy), http)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await http.aclose()
        await redis.aclose()

    app.router.lifespan_context = lifespan
    return app

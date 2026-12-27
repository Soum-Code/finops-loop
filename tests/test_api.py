import json

import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from finops_loop.api import create_app, step_from_messages
from finops_loop.governor import Governor
from finops_loop.mock_llm import app as mock_llm
from finops_loop.models import Settings

PRICES = {"big": {"input_usd_per_mtok": "1", "output_usd_per_mtok": "4"}}
SETTINGS = Settings(primary_url="http://primary", local_url="http://local", local_model="small", prices=PRICES)


class Upstream:
    """Records calls; behaviour per host can be replaced with a status or an exception."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.primary = self.local = 200

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        outcome = getattr(self, request.url.host)
        if isinstance(outcome, type):
            raise outcome("boom")
        return httpx.Response(outcome, headers={"retry-after": "30"} if outcome == 429 else {}, json={"usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    @property
    def hosts(self) -> list[str]:
        return [c.url.host for c in self.calls]


@pytest.fixture
def upstream():
    return Upstream()


@pytest.fixture
async def client(make_governor, upstream):
    app = create_app(SETTINGS, make_governor(), httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    transport = httpx.ASGITransport(app)
    async with httpx.AsyncClient(transport=transport, base_url="http://x", headers={"x-task-id": "job"}) as c:
        yield c


def history(repeats):
    """An agent that calls the same tool and gets the same error `repeats` times."""
    call = {"id": "c", "type": "function", "function": {"name": "fetch", "arguments": '{"url": "a"}'}}
    turn = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "403 forbidden"},
    ]
    return [{"role": "user", "content": "go"}, *turn * repeats]


def ask(client, messages, **extra):
    body = json.dumps({"model": "big", "messages": messages, **extra})  # escapes text httpx would refuse to send
    return client.post("/v1/chat/completions", content=body, headers={"content-type": "application/json"})


async def test_looping_agent_is_downgraded_then_refused(client, upstream):
    replies = [await ask(client, history(n)) for n in range(5)]
    assert [r.headers["x-finops-route"] for r in replies] == ["primary", "primary", "primary", "local", "deny"]
    assert replies[-1].status_code == 423
    assert upstream.hosts == ["primary", "primary", "primary", "local"]
    spent = (await client.get("/v1/tasks/job")).json()["spent"]
    assert spent == {"cost_nano_usd": 3 * (10 * 1000 + 5 * 4000), "tokens": 60}


async def test_api_key_goes_to_primary_only(client, upstream):
    client.headers["authorization"] = "Bearer caller-key"
    for n in (1, 2, 3):
        await ask(client, history(n), temperature=0)
    primary, _, local = upstream.calls
    assert primary.headers["authorization"] == "Bearer caller-key"
    assert "authorization" not in local.headers
    assert json.loads(primary.content)["temperature"] == 0
    assert json.loads(local.content)["model"] == "small"


@pytest.mark.parametrize("failure", [httpx.ConnectError, 404])
async def test_local_failure_falls_back_to_primary(client, upstream, failure):
    upstream.local = failure
    for n in (1, 2):
        await ask(client, history(n))
    reply = await ask(client, history(3))
    assert (reply.status_code, reply.headers["x-finops-route"]) == (200, "primary_fallback")


async def test_tripped_task_never_falls_back_to_primary(client, upstream, clock):
    for n in range(1, 5):
        await ask(client, history(n))
    clock.now += 61
    upstream.local, before = httpx.ConnectError, len(upstream.calls)
    assert (await ask(client, history(4))).status_code == 502
    assert upstream.hosts[before:] == ["local"]


@pytest.mark.parametrize(
    ("failure", "status", "charged"),
    [(httpx.ConnectError, 502, False), (httpx.ConnectTimeout, 502, False), (httpx.PoolTimeout, 502, False), (httpx.ReadTimeout, 504, True), (504, 504, True), (500, 500, False)],
)
async def test_failed_calls_are_settled(client, upstream, failure, status, charged):
    upstream.primary = failure
    assert (await ask(client, history(0))).status_code == status
    task = (await client.get("/v1/tasks/job")).json()
    assert task["reserved"]["tokens"] == 0
    assert (task["spent"]["tokens"] > 0) is charged


async def test_reservation_covers_every_choice(client, upstream):
    # 200k-token cap: 60k output fits once but not four times.
    assert (await ask(client, history(0), max_tokens=60_000)).status_code == 200
    assert (await ask(client, history(0), max_tokens=60_000, n=4)).status_code == 402
    assert (await ask(client, history(0), max_completion_tokens=1, max_tokens=10**6)).status_code == 402
    assert len(upstream.calls) == 1


async def test_input_reservation_allows_one_token_per_byte(client, upstream):
    digits = [{"role": "user", "content": "7," * 100_000}]
    assert (await ask(client, digits, max_tokens=1)).status_code == 402
    assert upstream.calls == []


async def test_input_of_unknown_cost_is_refused(client, upstream):
    image = {"type": "image_url", "image_url": {"url": "https://x/y.png"}}
    assert (await ask(client, [{"role": "user", "content": [image]}])).status_code == 400
    assert (await ask(client, [{"role": "user", "content": [{"type": "text", "text": "hi"}]}])).status_code == 200
    assert len(upstream.calls) == 1


async def test_bad_requests_reach_no_model(client, upstream):
    assert (await ask(client, history(0), stream=True)).status_code == 422
    assert (await ask(client, history(0), model="unpriced")).status_code == 400
    assert (await ask(client, [{"role": "user", "content": "\ud800"}])).status_code == 400
    assert (await ask(client, history(0), temperature=float("nan"))).status_code == 400
    del client.headers["x-task-id"]
    assert (await ask(client, history(0))).status_code == 422
    assert upstream.calls == []


@pytest.mark.parametrize("arguments", ["1" * 5000, "[" * 300 + "]" * 300, "[" * 100_000])
async def test_unprocessable_tool_arguments_are_a_400(client, upstream, arguments):
    messages = history(1)
    messages[1]["tool_calls"][0]["function"]["arguments"] = arguments
    assert (await ask(client, messages)).status_code == 400
    assert upstream.calls == []


async def test_paid_reply_survives_losing_redis(client, upstream, monkeypatch):
    async def down(*_):
        raise RedisConnectionError

    monkeypatch.setattr(Governor, "settle", down)
    assert (await ask(client, history(0))).status_code == 200


async def test_retry_after_reaches_the_caller(client, upstream):
    upstream.primary = 429
    assert (await ask(client, history(0))).headers["retry-after"] == "30"


async def test_redis_down_refuses(client, upstream, redis, monkeypatch):
    async def down(*_, **__):
        raise RedisConnectionError

    monkeypatch.setattr(redis, "lrange", down)
    assert (await ask(client, history(1))).status_code == 503
    assert upstream.calls == []


async def test_unknown_task_is_404(client):
    assert (await client.get("/v1/tasks/none")).status_code == 404


def test_parallel_tool_calls_form_one_step():
    calls = [{"function": {"name": "read", "arguments": json.dumps({"f": f})}} for f in "ab"]
    messages = [
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "content": "A"},
        {"role": "tool", "content": "B"},
    ]
    step = step_from_messages("job", messages)
    assert (step.tool, step.args, step.observation) == ("read", [["read", {"f": "a"}], ["read", {"f": "b"}]], "A\nB")


async def test_bundled_mock_speaks_the_same_protocol(make_governor):
    http = httpx.AsyncClient(transport=httpx.ASGITransport(mock_llm))
    app = create_app(SETTINGS, make_governor(), http)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://x") as c:
        reply = await c.post(
            "/v1/chat/completions",
            json={"model": "big", "messages": [{"role": "user", "content": "one two"}]},
            headers={"x-task-id": "job"},
        )
        assert reply.json()["usage"]["prompt_tokens"] == 2
        assert (await c.get("/v1/tasks/job")).json()["spent"]["tokens"] == reply.json()["usage"]["total_tokens"]

import asyncio
import json
import logging

import pytest

from finops_loop.detector import Fingerprint, MiniLMEmbedder, inspect
from finops_loop.logs import JsonFormatter
from finops_loop.models import BreakerState, Match, Policy, Reason, Route, Settings, Step, Usage

COST = Usage(cost_nano_usd=1000, tokens=100)


def step(tool="t", args=None, obs="", **kw):
    return Step(task_id="job", tool=tool, args=args, observation=obs, **kw)


async def run(governor, *steps):
    out = []
    for s in steps:
        decision = await governor.authorize(s, COST)
        if decision.route is not Route.DENY:
            await governor.settle(decision, COST)
        out.append(decision)
    return out


A, B, C = (step(args={"file": f}, obs=f"contents of {f}") for f in ("alpha", "beta", "gamma"))


async def test_exact_repeat_downgrades_then_kills(make_governor):
    got = await run(make_governor(), A, A, A, A)
    assert [d.route for d in got] == [Route.PRIMARY, Route.PRIMARY, Route.LOCAL, Route.DENY]
    assert got[-1].reason is Reason.LOOP and got[-1].state is BreakerState.OPEN


async def test_oscillation_is_killed(make_governor):
    got = await run(make_governor(), A, B, A, B, A)
    assert got[-1].reason is Reason.LOOP


async def test_rereading_each_file_once_is_not_a_loop(make_governor):
    got = await run(make_governor(), A, B, C, A, B, C)
    assert all(d.route is not Route.DENY for d in got)


async def test_rerunning_three_checks_after_each_edit_is_not_a_loop(make_governor):
    edits = [step("edit", {"patch": word}, "ok") for word in ("one", "two", "three", "four")]
    got = await run(make_governor(), *[s for e in edits for s in (e, A, B, C)])
    assert Route.DENY not in {d.route for d in got}


async def test_three_step_cycle_is_killed_on_its_third_round(make_governor):
    got = await run(make_governor(), A, B, C, A, B, C, A)
    assert [d.route is Route.DENY for d in got] == [False] * 6 + [True]


async def test_edit_test_cycle_resets_the_streak(make_governor):
    fail = step("pytest", {}, "1 failed: test_login")
    edits = [step("edit", {"patch": word}, "ok") for word in ("one", "two", "three", "four", "five")]
    got = await run(make_governor(), *[s for e in edits for s in (e, fail)])
    assert max(d.streak for d in got) == 1


async def test_calls_without_a_tool_result_are_never_a_loop(make_governor):
    got = await run(make_governor(), *[step(tool="")] * 6)
    assert {d.route for d in got} == {Route.PRIMARY}


async def test_resent_request_does_not_advance_the_streak(make_governor):
    resend = A.model_copy(update={"request_hash": "same-body"})
    got = await run(make_governor(), *[resend] * 6)
    assert {d.streak for d in got} == {0}


async def test_poll_tools_are_downgraded_but_not_killed(make_governor):
    poll = step("job_status", {"id": 7}, "pending")
    got = await run(make_governor(poll_tools={"job_status"}), *[poll] * 6)
    assert [d.route for d in got] == [Route.PRIMARY] * 2 + [Route.LOCAL] * 4


async def test_poll_tools_called_together_are_not_killed(make_governor):
    poll = step("job_a+job_b", {"id": 7}, "pending")
    got = await run(make_governor(poll_tools={"job_a", "job_b"}), *[poll] * 6)
    assert Route.DENY not in {d.route for d in got}


async def test_volatile_fields_are_ignored(make_governor):
    got = await run(
        make_governor(),
        step(args={"q": "x", "request_id": "1"}, obs="req_a1 failed at 2026-01-01T10:00:00Z after 120ms"),
        step(args={"request_id": "2", "q": "x"}, obs="req_b2 failed at 2026-01-01T10:00:09Z after 340ms"),
    )
    assert got[1].match is Match.EXACT


async def test_backfill_by_timestamp_is_not_a_repeat(make_governor):
    hours = [step("load", {"timestamp": f"2026-01-01T0{h}:00"}, "ok") for h in range(5)]
    assert {d.match for d in await run(make_governor(), *hours)} == {Match.NONE}


async def test_semantic_repeat_needs_equal_numbers(make_governor):
    def search(words):
        return step("search", {"q": words}, "no results found")

    got = await run(
        make_governor(action_similarity=0.8),
        search("fix redis timeout error page 2"),
        search("redis timeout error fix page 2"),
        search("redis timeout error fix page 3"),
    )
    assert [d.match for d in got] == [Match.NONE, Match.SEMANTIC, Match.NONE]


@pytest.mark.parametrize("to", ["{}@example.com", "{} Smith"])
async def test_same_message_to_different_people_is_not_a_repeat(make_governor, to):
    body = "the maintenance window starts tonight so please save all of your work before then"
    mails = [step("send", {"to": to.format(who), "body": body}, "sent") for who in ("ann", "ben", "cat", "dan")]
    assert {d.match for d in await run(make_governor(), *mails)} == {Match.NONE}


async def test_same_word_in_different_fields_is_not_a_repeat(make_governor):
    looks = [step("find", {field: "smith"}, "no results") for field in ("name", "city", "company", "email")]
    assert {d.match for d in await run(make_governor(), *looks)} == {Match.NONE}


@pytest.mark.parametrize(
    "command",
    ['grep -rn "{}" src with every python file included', "select all from people where city = '{}' and active", "git log --author={} for the main branch"],
)
async def test_commands_differing_in_one_word_are_not_repeats(make_governor, command):
    steps = [step("run", {"cmd": command.format(w)}, "no matches") for w in ("load", "read", "save", "init")]
    assert {d.match for d in await run(make_governor(action_similarity=0.5), *steps)} == {Match.NONE}


async def test_edits_differing_in_indentation_are_not_repeats(make_governor):
    edits = [step("edit", {"text": " " * n + "return x"}, "ok") for n in (0, 4, 8, 12)]
    assert Match.EXACT not in {d.match for d in await run(make_governor(), *edits)}


async def test_values_are_not_stored_readable(make_governor, redis):
    await run(make_governor(), step("login", {"user": "ann", "password": "hunter2"}, "SSN 123456789"))
    blob = (await redis.lrange("finops:{job}:steps", 0, -1))[0]
    assert b"hunter2" not in blob and b"ann" not in blob and b"123456789" not in blob


async def test_vectors_from_another_model_do_not_crash(make_governor, embedder, monkeypatch):
    governor, original = make_governor(), embedder.embed

    async def shorter(texts):
        return [v[:100] for v in await original(texts)]

    await run(governor, step(args={"q": "a b"}, obs="none found"))
    monkeypatch.setattr(embedder, "embed", shorter)
    assert (await run(governor, step(args={"q": "a c"}, obs="none found")))[0].match is Match.NONE


async def test_text_too_long_to_embed_is_hash_only(embedder):
    seen = await inspect(step(args={"body": "x " * 300}, obs="y " * 300), [], embedder, Policy())
    assert embedder.embedded == 0 and seen.fingerprint.action_vecs is None
    assert Fingerprint.load(seen.fingerprint.dump()) == seen.fingerprint


async def test_fingerprint_survives_storage(embedder):
    seen = await inspect(step(args={"to": "ann lee", "n": 2, "body": "see you soon"}, obs="sent ok"), [], embedder, Policy())
    loaded = Fingerprint.load(seen.fingerprint.dump())
    assert len(loaded.action_vecs) == 2 and loaded.literals == seen.fingerprint.literals
    assert loaded.observation_vec @ seen.fingerprint.observation_vec == pytest.approx(1, abs=1e-3)


async def test_rereading_a_growing_log_is_not_a_repeat(make_governor):
    logs = [step("read_log", {}, "build started " * 40 + "step done " * n) for n in range(5)]
    assert {d.match for d in await run(make_governor(), *logs)} == {Match.NONE}


@pytest.mark.parametrize("key", ["timeout", "timeout_s", "timeoutMs", "maxRetries", "retry-delay", "attempt"])
async def test_raising_a_retry_setting_is_still_a_repeat(make_governor, key):
    got = await run(make_governor(), *[step(args={"url": "a", key: n}, obs="refused") for n in (5, 10)])
    assert got[1].match is Match.EXACT


@pytest.mark.parametrize("key", ["waitlist", "page", "awaiting", "retrieve_id"])
async def test_similar_looking_keys_still_count(make_governor, key):
    got = await run(make_governor(), *[step(args={"url": "a", key: n}, obs="refused") for n in (5, 10)])
    assert got[1].match is Match.NONE


async def test_half_open_probe_closes_on_new_step_and_reopens_on_repeat(make_governor, clock):
    governor = make_governor()
    await run(governor, A, A, A, A)
    clock.now += 61
    probe, new = await run(governor, A, B)
    assert (probe.reason, probe.route, new.state) == (Reason.PROBE, Route.LOCAL, BreakerState.CLOSED)

    await run(governor, B, B, B)
    clock.now += 61
    again = await run(governor, B, B)
    assert [d.reason for d in again] == [Reason.PROBE, Reason.LOOP]
    assert (await governor.snapshot("job")).trips == 3


async def test_resent_probe_does_not_trip_again(make_governor, clock):
    governor = make_governor()
    await run(governor, A, A, A, A)
    clock.now += 61
    probe = A.model_copy(update={"request_hash": "probe"})
    assert [d.reason for d in await run(governor, probe, probe)] == [Reason.PROBE] * 2


async def test_only_one_probe_at_a_time(make_governor, clock):
    governor = make_governor()
    await run(governor, A, A, A, A)
    clock.now += 61
    first = await governor.authorize(A, COST)
    second = await governor.authorize(A, COST)
    assert (first.reason, second.reason) == (Reason.PROBE, Reason.PROBE_IN_FLIGHT)


async def test_parallel_calls_cannot_overshoot_the_cap(make_governor):
    governor = make_governor(max_tokens=350)
    steps = [step(args={"n": n}, obs=str(n)) for n in range(10)]
    got = await asyncio.gather(*(governor.authorize(s, COST) for s in steps))
    assert sum(d.route is not Route.DENY for d in got) == 3
    assert (await governor.snapshot("job")).reserved.tokens == 300


async def test_spent_budget_stays_open(make_governor, clock):
    governor = make_governor(max_cost_usd="0.000002")
    got = await run(governor, A, B)
    clock.now += 3600
    late = await governor.authorize(C, Usage(cost_nano_usd=0, tokens=0))
    assert [d.route for d in got] == [Route.PRIMARY] * 2
    assert (late.reason, late.state) == (Reason.BUDGET, BreakerState.OPEN)


async def test_abandoned_reservation_is_charged_once(make_governor, clock):
    governor = make_governor()
    lost = await governor.authorize(A, COST)
    clock.now += 301
    assert (await governor.snapshot("job")).spent == COST
    assert await governor.settle(lost, COST) is False
    assert (await governor.snapshot("job")).spent == COST


async def test_unknown_task_has_no_snapshot(make_governor):
    assert await make_governor().snapshot("nobody") is None


async def test_keys_expire(make_governor, redis):
    await run(make_governor(), A)
    assert {k: 0 < await redis.ttl(k) <= 86_400 for k in await redis.keys()} == {
        b"finops:{job}:state": True,
        b"finops:{job}:steps": True,
    }


def test_settings_reject_reservations_shorter_than_calls():
    with pytest.raises(ValueError, match="reservation_ttl_s"):
        Settings(request_timeout_s=200)


def test_log_lines_are_json():
    record = logging.LogRecord("n", logging.INFO, "", 0, "decision", None, None)
    record.data = {"route": "local"}
    entry = json.loads(JsonFormatter().format(record))
    assert (entry["event"], entry["route"]) == ("decision", "local")


async def test_real_minilm_separates_paraphrase_from_new_topic():
    try:
        real = MiniLMEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    except OSError:
        pytest.skip("MiniLM is not in the local cache")
    a, b, c = await real.embed(
        ["fix redis connection timeout", "how to resolve redis connection timeouts", "quarterly sales in Peru"]
    )
    assert a @ b > 0.9 > 0.5 > a @ c

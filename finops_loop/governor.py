"""Per-task circuit breaker and budget ledger. Every state change is one atomic Lua script."""

import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import cast

from redis.asyncio import Redis

from finops_loop.detector import Embedder, Fingerprint, Inspection, inspect
from finops_loop.models import BreakerState, Decision, Match, Policy, Reason, Route, Step, TaskSnapshot, Usage

log = logging.getLogger("finops_loop.governor")

# Shared prelude. Reservations past their deadline are charged in full: the caller died
# mid-call and the provider may have billed it.
_LEDGER = """
local state_key, resv_key, now = KEYS[1], KEYS[2], tonumber(ARGV[1])
local function int(n) return string.format('%.0f', n) end
local function field(name) return tonumber(redis.call('HGET', state_key, name) or '0') end
local held_cost, held_tokens, live = 0, 0, 0
local entries = redis.call('HGETALL', resv_key)
for i = 1, #entries, 2 do
  local cost, tokens, deadline = string.match(entries[i + 1], '(%d+):(%d+):(%d+)')
  if tonumber(deadline) <= now then
    redis.call('HINCRBY', state_key, 'cost', cost)
    redis.call('HINCRBY', state_key, 'tokens', tokens)
    redis.call('HDEL', resv_key, entries[i])
  else
    held_cost = held_cost + tonumber(cost)
    held_tokens = held_tokens + tonumber(tokens)
    live = live + 1
  end
end
local state = redis.call('HGET', state_key, 'state') or 'closed'
"""

_AUTHORIZE = (
    _LEDGER
    + """
local steps_key = KEYS[3]
local occurrences = tonumber(ARGV[2])
local resv_id, blob = ARGV[3], ARGV[4]
local need_cost, need_tokens = tonumber(ARGV[5]), tonumber(ARGV[6])
local cap_cost, cap_tokens = tonumber(ARGV[7]), tonumber(ARGV[8])
local downgrade_at, kill_at = tonumber(ARGV[9]), tonumber(ARGV[10])
local cooldown_ms, resv_ttl_ms = tonumber(ARGV[11]), tonumber(ARGV[12])
local window, state_ttl = tonumber(ARGV[13]), ARGV[14]
local killable, request_hash, gap = ARGV[15] == '1', ARGV[16], tonumber(ARGV[17])
local streak = field('streak')
local is_repeat = occurrences > 0
-- Calls with no new tool result, and resends of the same request, say nothing about looping.
local judged = blob ~= '' and (request_hash == '' or redis.call('HGET', state_key, 'request') ~= request_hash)

local function finish(route, reason)
  redis.call('HSET', state_key, 'state', state, 'streak', int(streak))
  redis.call('EXPIRE', state_key, state_ttl)
  redis.call('EXPIRE', resv_key, state_ttl)
  redis.call('EXPIRE', steps_key, state_ttl)
  return {route, state, reason, streak}
end
local function trip()
  state = 'open'
  redis.call('HSET', state_key, 'opened_at', int(now))
  redis.call('HINCRBY', state_key, 'trips', 1)
  return finish('deny', 'loop_detected')
end

local cost, tokens = field('cost'), field('tokens')
if cost >= cap_cost or tokens >= cap_tokens then
  state = 'open'
  return finish('deny', 'budget_exceeded')
end
if cost + held_cost + need_cost > cap_cost or tokens + held_tokens + need_tokens > cap_tokens then
  return finish('deny', 'budget_exceeded')
end

local probe = false
if state == 'open' then
  if now < field('opened_at') + cooldown_ms then return finish('deny', 'loop_detected') end
  -- The refused step comes back unchanged, so let one local call through before judging again.
  state, probe = 'half_open', true
elseif state == 'half_open' then
  if live > 0 then return finish('deny', 'probe_in_flight') end
  if not judged then
    probe = true
  elseif is_repeat and killable then
    return trip()
  else
    state, streak = 'closed', 0
  end
elseif judged then
  streak = is_repeat and streak + 1 or 0
  -- The state itself must recur kill_at - 1 times: re-reading files a, b, c once is not a loop.
  -- And since the last new step (gap < streak): re-running three checks after a new edit is not one.
  if killable and streak >= kill_at and occurrences >= kill_at - 1 and gap < streak then return trip() end
  state = streak >= downgrade_at and 'degraded' or 'closed'
end

redis.call('HSET', state_key, 'request', request_hash)
redis.call('HSET', resv_key, resv_id, int(need_cost) .. ':' .. int(need_tokens) .. ':' .. int(now + resv_ttl_ms))
if probe then return finish('local', 'half_open_probe') end
if judged then
  redis.call('LPUSH', steps_key, blob)
  redis.call('LTRIM', steps_key, 0, window - 1)
end
if state == 'degraded' then return finish('local', 'retry_downgraded') end
return finish('primary', 'ok')
"""
)

# HDEL makes settling idempotent; a reservation that already expired was charged above.
_SETTLE = """
if redis.call('HDEL', KEYS[2], ARGV[1]) == 0 then return 0 end
redis.call('HINCRBY', KEYS[1], 'cost', ARGV[2])
redis.call('HINCRBY', KEYS[1], 'tokens', ARGV[3])
redis.call('EXPIRE', KEYS[1], ARGV[4])
return 1
"""

_SNAPSHOT = (
    _LEDGER
    + """
if redis.call('EXISTS', state_key) == 0 then return {} end
return {state, field('streak'), field('trips'), int(field('cost')), int(field('tokens')), int(held_cost), int(held_tokens)}
"""
)


class Governor:
    def __init__(
        self, redis: Redis, embedder: Embedder, policy: Policy, clock: Callable[[], float] = time.time
    ) -> None:
        self._redis = redis
        self._embedder = embedder
        self._policy = policy
        self._clock = clock
        self._authorize = redis.register_script(_AUTHORIZE)
        self._settle = redis.register_script(_SETTLE)
        self._snapshot = redis.register_script(_SNAPSHOT)

    @staticmethod
    def _keys(task_id: str) -> list[str]:
        return [f"finops:{{{task_id}}}:{suffix}" for suffix in ("state", "resv", "steps")]

    def _now_ms(self) -> int:
        return int(self._clock() * 1000)

    async def authorize(self, step: Step, worst_case: Usage) -> Decision:
        """Judge a step and reserve the worst-case cost of the LLM call that would follow it."""
        started = time.perf_counter()
        policy = self._policy
        keys = self._keys(step.task_id)
        seen: Inspection | None = None
        if not step.is_empty:
            blobs = await cast(Awaitable[list[bytes]], self._redis.lrange(keys[2], 0, policy.window - 1))
            seen = await inspect(step, [Fingerprint.load(b) for b in blobs], self._embedder, policy)
        reservation_id = uuid.uuid4().hex
        route, state, reason, streak = cast(
            tuple[bytes, bytes, bytes, int],
            await self._authorize(
                keys=keys,
                args=[
                    self._now_ms(),
                    seen.occurrences if seen else 0,
                    reservation_id,
                    seen.fingerprint.dump() if seen else b"",
                    worst_case.cost_nano_usd,
                    worst_case.tokens,
                    policy.max_cost_nano_usd,
                    policy.max_tokens,
                    policy.downgrade_streak,
                    policy.kill_streak,
                    policy.cooldown_s * 1000,
                    policy.reservation_ttl_s * 1000,
                    policy.window,
                    policy.state_ttl_s,
                    int(not policy.poll_tools.issuperset(step.tool.split("+"))),
                    step.request_hash,
                    seen.gap if seen else 0,
                ],
            ),
        )
        decision = Decision(
            task_id=step.task_id,
            reservation_id=reservation_id,
            route=Route(route.decode()),
            state=BreakerState(state.decode()),
            reason=Reason(reason.decode()),
            match=seen.match if seen else Match.NONE,
            streak=streak,
        )
        log.log(
            logging.WARNING if decision.route is Route.DENY else logging.INFO,
            "decision",
            extra={
                "data": {
                    **decision.model_dump(mode="json"),
                    "tool": step.tool,
                    "state_hash": seen.fingerprint.state_hash[:16] if seen else None,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
                }
            },
        )
        return decision

    async def settle(self, decision: Decision, actual: Usage) -> bool:
        """Replace a reservation with what the call really used. False if it was already closed."""
        closed = await self._settle(
            keys=self._keys(decision.task_id)[:2],
            args=[decision.reservation_id, actual.cost_nano_usd, actual.tokens, self._policy.state_ttl_s],
        )
        log.info(
            "settled",
            extra={"data": {"task_id": decision.task_id, "applied": bool(closed), **actual.model_dump()}},
        )
        return bool(closed)

    async def snapshot(self, task_id: str) -> TaskSnapshot | None:
        row = cast(
            list[bytes | int], await self._snapshot(keys=self._keys(task_id)[:2], args=[self._now_ms()])
        )
        if not row:
            return None
        state, streak, trips, cost, tokens, held_cost, held_tokens = row
        return TaskSnapshot(
            task_id=task_id,
            state=BreakerState(cast(bytes, state).decode()),
            streak=int(streak),
            trips=int(trips),
            spent=Usage(cost_nano_usd=int(cost), tokens=int(tokens)),
            reserved=Usage(cost_nano_usd=int(held_cost), tokens=int(held_tokens)),
        )

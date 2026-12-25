"""Time Governor.authorize against a real Redis with a full 12-step window.

  uv run python -m benchmarks.latency

Every step is new, so the embedding path is always taken and cheap hash hits cannot hide it.
Creates only keys of tasks named latency-*, and deletes them afterwards.
"""

import asyncio
import time

import numpy as np
from redis.asyncio import Redis

from benchmarks.run import NoEmbedder
from finops_loop.detector import Embedder, MiniLMEmbedder
from finops_loop.governor import Governor
from finops_loop.models import Policy, Settings, Step, Usage

SAMPLES = 400
WARMUP = 20
SHORT = "Error: connection to the upstream service timed out"
LONG = ("The search returned an article about connection pools and blocking calls. " * 6)[:395]


async def measure(redis: Redis, embedder: Embedder, name: str, observation: str) -> None:
    governor = Governor(redis, embedder, Policy(max_tokens=10**9))
    task_id, times = f"latency-{time.time_ns()}", []
    for i in range(SAMPLES + WARMUP):
        step = Step(task_id=task_id, tool="search", args={"query": f"redis timeout {i}"}, observation=observation)
        started = time.perf_counter()
        decision = await governor.authorize(step, Usage(cost_nano_usd=1, tokens=1))
        times.append((time.perf_counter() - started) * 1000)
        await governor.settle(decision, Usage(cost_nano_usd=1, tokens=1))
    await redis.delete(*[f"finops:{{{task_id}}}:{k}" for k in ("state", "steps", "resv")])
    p50, p95, p99 = np.percentile(times[WARMUP:], [50, 95, 99])
    print(f"{name:<44} p50 {p50:6.2f} ms   p95 {p95:6.2f} ms   p99 {p99:6.2f} ms")


async def main() -> None:
    settings = Settings()
    redis: Redis = Redis.from_url(settings.redis_url)
    real = MiniLMEmbedder(settings.embedding_model)
    print(f"{SAMPLES} samples each, one caller")
    await measure(redis, NoEmbedder(), "loop + budget check, no embedding model", SHORT)
    await measure(redis, real, "with MiniLM, 51-character observation", SHORT)
    await measure(redis, real, "with MiniLM, 395-character observation", LONG)
    await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())

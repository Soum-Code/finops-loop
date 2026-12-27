"""Replay synthetic traces through the governor: savings, wrongful kills and wrongful downgrades.

  uv run python -m benchmarks.run --split dev       compares thresholds (use this to choose)
  uv run python -m benchmarks.run --split holdout4  reports the default policy on unseen text

The test split exposed wrongful kills of batch emails. The detector was changed because of it, so
it no longer counts as unseen. The same happened with holdout2 and messages to people with full names.
A code review then exposed kills of shell and SQL searches and of lookups in different fields, so two
legitimate categories were added and holdout4 was written. A later change, found in
recordings of real agents (see recordings.py), left its scores the same.

A replay cannot show whether the local model would have rescued or derailed a task.
"""

import argparse
import asyncio
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

import fakeredis
import numpy as np

from benchmarks.traces import LEGITIMATE, LOOPS, Trace, build
from finops_loop.detector import Embedder, MiniLMEmbedder, Vector
from finops_loop.governor import Governor
from finops_loop.models import Policy, Reason, Route, Settings, Usage

OUTPUT_TOKENS = 250
NEVER = 10**6


def call_tokens(index: int) -> int:
    """Assumed size of LLM call number `index`: the context grows with every step."""
    return 1500 + 400 * index + OUTPUT_TOKENS


class CachedEmbedder:
    """Real MiniLM vectors, computed once so that every policy is compared on the same ones."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._cache: dict[str, Vector] = {}

    async def embed(self, texts: list[str]) -> list[Vector]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            self._cache.update(zip(missing, await self._inner.embed(missing), strict=True))
        return [self._cache[t] for t in texts]


class NoEmbedder:
    """Zero vectors are similar to nothing, which leaves hashes only."""

    async def embed(self, texts: list[str]) -> list[Vector]:
        return [np.zeros(1, dtype=np.float32) for _ in texts]


@dataclass
class Result:
    wasted: dict[str, int] = field(default_factory=lambda: defaultdict(int))  # unguarded, after onset
    paid: dict[str, int] = field(default_factory=lambda: defaultdict(int))  # guarded, after onset
    local: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    count: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    loop_kills: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    budget_kills: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    downgraded: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))


async def replay(traces: list[Trace], embedder: Embedder, policy: Policy) -> Result:
    governor = Governor(fakeredis.FakeAsyncRedis(), embedder, policy)
    result = Result()
    for number, trace in enumerate(traces):
        name, stopped = trace.category, False
        result.count[name] += 1
        for i, step in enumerate(trace.steps):
            tokens = call_tokens(i)
            wasted = trace.onset is not None and i >= trace.onset
            result.wasted[name] += tokens * wasted
            result.calls[name] += 1
            if stopped:
                continue
            usage = Usage(cost_nano_usd=0, tokens=tokens)
            decision = await governor.authorize(step.model_copy(update={"task_id": f"t{number}"}), usage)
            if decision.route is Route.DENY:
                stopped = True
                kills = result.loop_kills if decision.reason is Reason.LOOP else result.budget_kills
                kills[name] += 1
                continue
            await governor.settle(decision, usage)
            local = decision.route is Route.LOCAL
            result.downgraded[name] += local
            result.paid[name] += tokens * (wasted and not local)
            result.local[name] += tokens * (wasted and local)
    return result


def wilson(hits: int, total: int) -> str:
    """Rate with a 95% Wilson interval."""
    z, p = 1.96, hits / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    low, high = ((centre + s * spread) / (1 + z * z / total) for s in (-1, 1))
    return f"{hits}/{total} = {p:.1%} [{max(low, 0):.1%}, {high:.1%}]"


def summary(label: str, r: Result) -> None:
    loops, legit = [f.__name__ for f in LOOPS], [f.__name__ for f in LEGITIMATE]

    def total(d: dict[str, int], names: list[str]) -> int:
        return sum(d[n] for n in names)

    wasted, paid = total(r.wasted, loops), total(r.paid, loops)
    print(f"\n{label}")
    print(f"  paid tokens after loop onset  {wasted:,} -> {paid:,}  ({1 - paid / wasted:.1%} less)")
    print(f"  of which moved to local model {total(r.local, loops):,}")
    print(f"  loops killed                  {wilson(total(r.loop_kills, loops), total(r.count, loops))}")
    print(f"  legitimate traces killed      {wilson(total(r.loop_kills, legit), total(r.count, legit))}")
    print(f"  legitimate calls downgraded   {wilson(total(r.downgraded, legit), total(r.calls, legit))}")


def by_category(r: Result) -> None:
    print("\n  category                  killed   paid waste     downgraded calls")
    for name, count in r.count.items():
        waste = f"{r.paid[name] / r.wasted[name]:.0%} of base" if r.wasted[name] else "-"
        print(f"  {name:<25} {r.loop_kills[name]:>2}/{count:<4} {waste:<14} {r.downgraded[name]}/{r.calls[name]}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test", "holdout", "holdout2", "holdout3", "holdout4"], required=True)
    parser.add_argument("--per-category", type=int, default=10)
    options = parser.parse_args()
    logging.getLogger("finops_loop").setLevel(logging.ERROR)
    traces = build(options.split, options.per_category)
    embedder = CachedEmbedder(MiniLMEmbedder(Settings().embedding_model))
    print(f"split={options.split}, {options.per_category} synthetic traces per category")

    if options.split == "dev":
        for action in (0.85, 0.90, 0.95):
            for observation in (0.80, 0.90):
                policy = Policy(action_similarity=action, observation_similarity=observation)
                summary(f"action>={action} observation>={observation}", await replay(traces, embedder, policy))
        summary("defaults, downgrade_streak=1", await replay(traces, embedder, Policy(downgrade_streak=1)))
        by_category(await replay(traces, embedder, Policy()))
        return

    summary("budget cap only", await replay(traces, NoEmbedder(), Policy(downgrade_streak=NEVER, kill_streak=NEVER)))
    summary("hashes only", await replay(traces, NoEmbedder(), Policy()))
    full = await replay(traces, embedder, Policy())
    summary("hashes + embeddings (default policy)", full)
    by_category(full)
    polling = Policy(poll_tools=frozenset({"job_status"}))
    summary("default policy + poll_tools=job_status", await replay(traces, embedder, polling))


if __name__ == "__main__":
    asyncio.run(main())

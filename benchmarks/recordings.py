"""Replay recorded runs of real coding agents: how often is a run that went on to succeed killed?

Download one file by hand (they are not part of this repository), then name it:

  smith   SWE-bench/SWE-smith-trajectories  data/tool-00004-of-00008.parquet   (MIT)
  nebius  nebius/SWE-agent-trajectories     data/train-00006-of-00012.parquet  (CC BY 4.0)

  uv run --with pyarrow python -m benchmarks.recordings smith path/to/file.parquet

Tool calls are mostly parsed from the agents' text. Budgets are off, so only the loop check is scored. The recording
goes on as it happened, so this cannot show what an agent would have done after a downgrade.
"""

import argparse
import asyncio
import json
import logging
import random
import re
from typing import Any

import fakeredis

from benchmarks.run import wilson
from finops_loop.detector import MiniLMEmbedder
from finops_loop.governor import Governor
from finops_loop.models import Policy, Route, Settings, Step, Usage

RUNS = 500  # per outcome
FREE = Usage(cost_nano_usd=0, tokens=0)
CALL = re.compile(r"<function=([\w-]+)>(.*?)</function>", re.S)
ARGUMENT = re.compile(r"<parameter=([\w-]+)>(.*?)</parameter>", re.S)
FENCE = re.compile(r"```\w*\n(.*?)\n?```", re.S)


def plain(content: Any) -> str:
    return content if isinstance(content, str) else "".join(part.get("text", "") for part in content or [])


def parse(run: str, messages: list[dict[str, Any]]) -> list[Step]:
    """Steps that were followed by another LLM call; the last one had no call to save."""
    steps: list[Step] = []
    for turn, result, after in zip(messages, messages[1:], messages[2:], strict=False):
        if turn["role"] not in ("assistant", "ai") or after["role"] != turn["role"]:
            continue
        if "content" in turn:
            observation = plain(result["content"]).removeprefix("OBSERVATION:\n")
            if written := CALL.findall(plain(turn["content"])):
                tool, args = written[-1][0], dict(ARGUMENT.findall(written[-1][1]))
            else:
                call = turn["tool_calls"][-1]["function"]
                tool, args = call["name"], json.loads(call["arguments"])
        else:
            command = FENCE.findall(turn["text"])[0]
            tool, args, observation = command.split(None, 1)[0], {"input": command}, result["text"]
        steps.append(Step(task_id=run, tool=tool, args=args, observation=observation))
    return steps


def unseen(solved: list[bool]) -> dict[int, bool]:
    """Rows to score. The first sample was read while fixing the detector, so it is left out."""
    first, rows = random.Random(1), {ok: [i for i, x in enumerate(solved) if x is ok] for ok in (True, False)}
    read = {i for ok in (True, False) for i in first.sample(rows[ok], RUNS)}
    return {i: ok for ok in (True, False) for i in random.Random(2).sample([i for i in rows[ok] if i not in read], RUNS)}


async def main() -> None:
    import pyarrow.parquet as pq  # type: ignore[import-not-found,unused-ignore]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["smith", "nebius"])
    parser.add_argument("file")
    options = parser.parse_args()
    label, column = ("resolved", "messages") if options.dataset == "smith" else ("target", "trajectory")
    logging.getLogger("finops_loop").setLevel(logging.ERROR)
    file = pq.ParquetFile(options.file)
    chosen = unseen(file.read(columns=[label])[label].to_pylist())
    policy = Policy(max_cost_usd=10**6, max_tokens=10**12)
    governor = Governor(fakeredis.FakeAsyncRedis(), MiniLMEmbedder(Settings().embedding_model), policy)
    killed, calls, cut, downgraded = ({True: 0, False: 0} for _ in range(4))
    row = -1
    for batch in file.iter_batches(batch_size=100, columns=[column]):
        for cell in batch[column]:
            row += 1
            if row not in chosen:
                continue
            ok, value = chosen[row], cell.as_py()
            steps = parse(str(row), json.loads(value) if isinstance(value, str) else value)
            calls[ok] += len(steps)
            for i, step in enumerate(steps):
                decision = await governor.authorize(step, FREE)
                if decision.route is Route.DENY:
                    killed[ok] += 1
                    cut[ok] += len(steps) - i
                    break
                downgraded[ok] += decision.route is Route.LOCAL
                await governor.settle(decision, FREE)
    for ok in (True, False):
        print(f"{options.dataset}, {'solved' if ok else 'unsolved'} runs")
        print(f"  killed            {wilson(killed[ok], RUNS)}")
        print(f"  calls cut off     {cut[ok]}/{calls[ok]} = {cut[ok] / calls[ok]:.1%}")
        print(f"  calls downgraded  {downgraded[ok]}/{calls[ok]} = {downgraded[ok] / calls[ok]:.1%}")


if __name__ == "__main__":
    asyncio.run(main())

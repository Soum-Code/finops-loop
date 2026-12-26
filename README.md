# FinOps-Loop

A proxy that stops AI agents from burning money in loops. Point an agent's OpenAI-compatible base URL at it
and send an `X-Task-ID` header. Before every LLM call it checks the task's budget and whether the agent is
repeating itself, then allows the call, sends it to a local model, or refuses it.

## Run it

Needs Docker Desktop and the embedding model in your Hugging Face cache. Download the model once:

```powershell
uv run python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"
```

```powershell
docker compose up -d --build
```

This starts the proxy on `http://127.0.0.1:8100` with Redis and a mock LLM. No key or paid service is used. If the
port is taken, set `$env:FINOPS_PORT` first.

```powershell
$body = @{ model = 'mock-large'; messages = @(@{ role = 'user'; content = 'hello' }) } | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8100/v1/chat/completions -Method Post -Body $body -ContentType 'application/json' -Headers @{ 'X-Task-ID' = 'demo' }
```

```powershell
Invoke-RestMethod http://127.0.0.1:8100/v1/tasks/demo
```

### With a real provider and Ollama

Set prices from your provider's current price list. A model without a price is refused. The caller's
`Authorization` header is forwarded to the primary only; the proxy stores no key.

```powershell
$env:FINOPS_PRIMARY_URL = 'https://your-provider.example'
$env:FINOPS_PRICES = '{"your-model":{"input_usd_per_mtok":"0","output_usd_per_mtok":"0"}}'
$env:FINOPS_LOCAL_URL = 'http://ollama:11434'
docker compose --profile ollama up -d
docker compose exec ollama ollama pull qwen2.5:1.5b
```

Ollama silently cuts prompts longer than its context setting, so raise `OLLAMA_CONTEXT_LENGTH` for long tasks.

## How it decides

| Breaker state | Entered when | Effect |
|---|---|---|
| closed | the last tool result is new | primary model |
| degraded | 2 repeats in a row | local model |
| open | 3 repeats in a row and this state seen 3 times, or budget spent | refused: 423 loop, 402 budget |
| half_open | 60 s after a loop trip | one local call; a new step closes it, a repeat reopens it |

- **Repeat:** the same tool, arguments and result as one of the last 12 steps. Compared by SHA-256 first.
  Request ids and retry settings (such as `timeout` or `max_retries`) are ignored in arguments; timestamps and
  durations are masked in results. If the hash misses, MiniLM similarity must be 0.90 or more for the result and
  for each argument separately. Numbers and single-word arguments must match exactly. Arguments or results over
  300 characters are compared by hash only.
- **Not judged:** calls with no new tool result, and resends of the same request. The budget still applies.
- **Budget:** the worst case is reserved before a call and corrected to real usage after it, in one atomic Redis
  script, so parallel calls cannot overshoot together. Calls with unknown outcome are charged in full.
- **Failures:** Redis down means refuse (503). Ollama down means use the primary, except for a tripped task.

Settings are environment variables, for example `FINOPS_POLICY__MAX_COST_USD`, `FINOPS_POLICY__MAX_TOKENS` and
`FINOPS_POLICY__POLL_TOOLS='["job_status"]'`. All of them are in `finops_loop/models.py`.

| Redis key | Holds | TTL |
|---|---|---|
| `finops:{task}:state` | breaker state, spend, streak | 24 h since last call |
| `finops:{task}:steps` | last 12 step hashes and vectors, no text | 24 h since last call |
| `finops:{task}:resv` | calls in flight | 24 h; each one is charged after 5 min |

## Measured results

Measured on 2026-12-26 on a Ryzen 7 8840HS, Windows 11, Python 3.13, Redis 7 in Docker Desktop.

**The traces are synthetic and written by the author of the detector.** They show how it behaves on known
patterns, not how often real agents loop. Token sizes are assumed (1,500 + 400 per step in, 250 out). Loops run
up to 25 steps unguarded; a longer baseline would make the savings look bigger. `holdout3` split, 90 looping and
150 legitimate traces, 95% intervals:

| Policy | Paid tokens after loop starts | Loops stopped | Legitimate tasks killed | Legitimate calls downgraded |
|---|---|---|---|---|
| Budget cap only | 3.4% less | 0/90 | 0/150 (0-2.5%) | 0% |
| Hashes only | 69.5% less | 50/90 | 5/150 = 3.3% (1.4-7.6%) | 3.6% |
| **Hashes + embeddings (default)** | **75.6% less** | **66/90** | **5/150 = 3.3% (1.4-7.6%)** | 3.6% |
| Default + `POLL_TOOLS` | 75.6% less | 66/90 | 0/150 (0-2.5%) | 5.2% |

- All 5 wrongful kills are polling: "pending" returned several times. List such tools in `POLL_TOOLS`.
- Thresholds were chosen on the `dev` split. Two later splits each exposed wrongful kills of messages sent to
  several people (first by email address, then by full name: 14 of 140 legitimate traces killed on `holdout2`).
  The detector was changed each time, and `holdout3` was written after the last change and run once.
- Reworded searches are caught in 6 of 10 traces.

**Loops it misses (0/10 each).** Only the budget cap stops these:
- A long error with one changing word. Matching these also killed agents that re-read a growing log.
- A stuck call with a different, new step between repeats. It has the same shape as edit, test, edit, test.

**Latency** of the check, every step new, worst of three runs of 400 samples:

| | p50 | p95 |
|---|---|---|
| Loop and budget check, without the embedding model | 2.5 ms | 3.6 ms |
| With MiniLM, 51-character result | 7.8 ms | 9.7 ms |
| With MiniLM, 295-character result | 10.2 ms | 13.3 ms |

The 15 ms p95 target is met with MiniLM's inference counted, for one caller at a time. The model is converted to
8-bit ONNX at startup, which adds a few seconds.

**A real local model** was tried once: Qwen2.5-0.5B (4-bit) on a llama.cpp server took the downgraded call. It asked
for the same failing page again, so expect the downgrade to make a loop free, not to solve it.

## Tests

```powershell
uv run pytest
```

Runs offline on an in-memory Redis. To use a disposable real one, set `FINOPS_TEST_REDIS_URL` (the database is wiped).

```powershell
uv run python -m benchmarks.run --split holdout3
```

```powershell
docker compose up -d redis; uv run python -m benchmarks.latency
```

## Limits

- Streaming is rejected, and only the OpenAI chat format is supported.
- An agent that changes its own `X-Task-ID` gets a new budget. There is no authentication; ports bind to localhost.
- The replay cannot show whether a local model rescues or derails a task.

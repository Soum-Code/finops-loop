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

This starts the proxy on `http://127.0.0.1:8100` with Redis and a mock LLM. No key or paid service is used.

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

- **Repeat:** the same tool, arguments and result as one of the last 12 steps. Compared by SHA-256 first, with
  request ids masked, and timestamps and durations masked in results. If that misses, by MiniLM similarity (0.90 or more for both
  arguments and result). Numbers and identifiers must always match exactly; embeddings judge prose only.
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

Measured on 2026-12-25 on a Ryzen 7 8840HS, Windows 11, Python 3.13, Redis 7 in Docker Desktop.

**The traces are synthetic and written by the author of the detector.** They show how it behaves on known
patterns, not how often real agents loop. Token sizes are assumed (1,500 + 400 per step in, 250 out). Loops run
up to 25 steps unguarded; a longer baseline would make the savings look bigger. Holdout split, 90 looping and
110 legitimate traces, 95% intervals:

| Policy | Paid tokens after loop starts | Loops stopped | Legitimate tasks killed | Legitimate calls downgraded |
|---|---|---|---|---|
| Budget cap only | 3.9% less | 0/90 | 0/110 (0-3.4%) | 0% |
| Hashes only | 56.6% less | 40/90 | 7/110 = 6.4% (3.1-12.6%) | 4.5% |
| **Hashes + embeddings (default)** | **64.4% less** | **60/90** | **7/110 = 6.4% (3.1-12.6%)** | 5.1% |
| Default + `POLL_TOOLS` | 64.4% less | 60/90 | 0/110 (0-3.4%) | 7.0% |

- All 7 wrongful kills are polling: "pending" returned several times. List such tools in `POLL_TOOLS`.
- Thresholds were chosen on the `dev` split. The `test` split then exposed wrongful kills of batch emails, the
  detector was changed, and `holdout` was written afterwards and run once.

**Loops it misses (0/10 each).** Only the budget cap stops these:
- a number that changes on every retry, such as a growing timeout
- a long error (over 400 characters) with one changing word
- a stuck call with a different, new step between repeats

**Latency** of the check, 400 samples, every step new:

| | p50 | p95 |
|---|---|---|
| Loop and budget check, without the embedding model | 2.5 ms | 4.6 ms |
| With MiniLM, 51-character result | 18.5 ms | 31.2 ms |
| With MiniLM, 395-character result | 29.3 ms | 40.0 ms |

The 15 ms target is met without model inference. It is **not** met when MiniLM's own inference is counted.

## Tests

```powershell
uv run pytest
```

Runs offline on an in-memory Redis. To use a disposable real one, set `FINOPS_TEST_REDIS_URL` (the database is wiped).

```powershell
uv run python -m benchmarks.run --split holdout
```

```powershell
docker compose up -d redis; uv run python -m benchmarks.latency
```

## Limits

- Streaming is rejected, and only the OpenAI chat format is supported.
- An agent that changes its own `X-Task-ID` gets a new budget. There is no authentication; ports bind to localhost.
- The replay cannot show whether a local model rescues or derails a task.

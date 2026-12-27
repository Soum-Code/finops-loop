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
| open | 3 repeats in a row and this state seen 3 times, once since the last new step; or budget spent | refused: 423 loop, 402 budget |
| half_open | 60 s after a loop trip | one local call; a new step closes it, a repeat reopens it |

- **Repeat:** the same tool, arguments and result as one of the last 12 steps. Compared by SHA-256 first.
  Request ids and retry settings (such as `timeout` or `max_retries`) are ignored in arguments; timestamps and
  durations are masked in results. If the hash misses, MiniLM similarity must be 0.90 or more for the result and
  for each argument separately. Argument names, numbers, single words and anything that looks like code (shell, SQL,
  paths) must match exactly. Arguments or results over 300 characters are compared by hash only.
- **Not judged:** calls with no new tool result, and resends of the same request. The budget still applies.
- **Budget:** the worst case is reserved before a call and corrected to real usage after it, in one atomic Redis
  script, so parallel calls cannot overshoot together. Input is reserved at one token per byte, about 3-4 times what
  normal text uses, so a long prompt can be refused before the budget is really spent: raise the caps for long
  contexts. Timeouts, including a 504 from the provider, are charged in full; other error replies are charged zero.
- **Failures:** Redis down means refuse (503). Ollama down means use the primary, except for a tripped task.

Settings are environment variables, for example `FINOPS_POLICY__MAX_COST_USD`, `FINOPS_POLICY__MAX_TOKENS` and
`FINOPS_POLICY__POLL_TOOLS='["job_status"]'`. All of them are in `finops_loop/models.py`.

| Redis key | Holds | TTL |
|---|---|---|
| `finops:{task}:state` | breaker state, spend, streak | 24 h since last call |
| `finops:{task}:steps` | last 12 steps: tool names, hashes and vectors, no readable values | 24 h since last call |
| `finops:{task}:resv` | calls in flight | 24 h; each one is charged after 5 min |

The hashes are not anonymous: someone who can read Redis could guess a short value and check it.

## Measured results

Measured on 2026-12-27 on a Ryzen 7 8840HS, Windows 11, Python 3.13, Redis 7 in Docker Desktop.

**These traces are synthetic and written by the author of the detector.** They show how it behaves on known
patterns, not how often real agents loop (see below). Token sizes are assumed (1,500 + 400 per step in, 250 out). Loops run
up to 25 steps unguarded; a longer baseline would make the savings look bigger. `holdout4` split, 90 looping and
170 legitimate traces, 95% intervals:

| Policy | Paid tokens after loop starts | Loops stopped | Legitimate tasks killed | Legitimate calls downgraded |
|---|---|---|---|---|
| Budget cap only | 4.6% less | 0/90 | 0/170 (0-2.2%) | 0% |
| Hashes only | 69.7% less | 50/90 | 6/170 = 3.5% (1.6-7.5%) | 2.8% |
| **Hashes + embeddings (default)** | **74.0% less** | **60/90** | **6/170 = 3.5% (1.6-7.5%)** | 2.8% |
| Default + `POLL_TOOLS` | 74.0% less | 60/90 | 0/170 (0-2.2%) | 4.7% |

- All 6 wrongful kills are polling: "pending" returned several times. List such tools in `POLL_TOOLS`.
- Thresholds were chosen on the `dev` split. Two later splits and a code review each exposed wrongful kills:
  messages to several people, shell and SQL searches, and one value looked up in different fields. The detector was
  changed each time and `holdout4` was written. One later change, made after reading real runs, left its scores
  exactly the same.
- Reworded searches are the weak spot: 0 of 10 stopped here, 6 of 10 on the previous split. It depends on the
  wording. When the agent also returned to the same page between searches, 10 of 10 were stopped.

**Real recorded runs.** 2,000 runs of coding agents on GitHub issues, replayed with budgets off. A solved run that is
killed is a wrongful kill. 95% intervals:

| Agent | Runs | Killed | Calls cut off |
|---|---|---|---|
| Claude 3.5/3.7 and GPT-4o, solved | 500 | 0 (0-0.8%) | 0% |
| Claude 3.5/3.7 and GPT-4o, unsolved | 500 | 5 = 1.0% (0.4-2.3%) | 1.6% |
| Fine-tuned Llama, solved | 500 | 11 = 2.2% (1.2-3.9%) | 2.9% |
| Fine-tuned Llama, unsolved | 500 | 110 = 22.0% (18.6-25.8%) | 22.2% |

- Strong agents rarely loop, so expect little saving there. The weaker agent looped often.
- All 11 killed runs were really repeating themselves (the same rejected edit, the same files) and got out alone.
- A separate 2,000 runs were read first. They showed one healthy pattern being killed, re-running the same three
  checks after a new edit, which was then fixed. On the runs above that fix changed only one kill in each unsolved row.
- Most tool calls were parsed from text. A replay cannot show what the agent would have done after a downgrade.
- Sources: [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) (MIT) and
  [SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) by Nebius (CC BY 4.0).
  `benchmarks/recordings.py` says which files to download and how to run it.

**Loops it misses (0/10 each).** Only the budget cap stops these:
- A long error with one changing word. Matching these also killed agents that re-read a growing log.
- A stuck call with a different, new step between repeats. It has the same shape as edit, test, edit, test.

**Latency** of the check, every step new, worst of six runs of 400 samples:

| | p50 | p95 |
|---|---|---|
| Loop and budget check, without the embedding model | 3.4 ms | 6.5 ms |
| With MiniLM, 51-character result | 10.4 ms | 16.2 ms |
| With MiniLM, 295-character result | 13.4 ms | 17.7 ms |

The target was 15 ms p95 without model inference, and it is met. With MiniLM's own inference included it is not
reliably met: these runs shared the laptop with other programs, and on a quieter day the same table read 3.6, 9.7 and
13.3 ms. All of this is for one caller at a time. The model is converted to 8-bit ONNX at startup, which adds a few
seconds.

**A real local model** was tried once: Qwen2.5-0.5B (4-bit) on a llama.cpp server took the downgraded call. It asked
for the same failing page again, so expect the downgrade to make a loop free, not to solve it.

## Tests

```powershell
uv run pytest
```

Runs offline on an in-memory Redis. To use a disposable real one, set `FINOPS_TEST_REDIS_URL` (the database is wiped).

```powershell
uv run python -m benchmarks.run --split holdout4
```

```powershell
docker compose up -d redis; uv run python -m benchmarks.latency
```

## Limits

- Streaming is rejected, and only the OpenAI chat format is supported. Images, audio and files are refused, because
  their cost cannot be bounded in advance.
- Without an output limit from the caller, `max_tokens` is added. For models that reject it, such as OpenAI's o-series,
  send `max_completion_tokens` yourself.
- An agent that changes its own `X-Task-ID` gets a new budget. There is no authentication; ports bind to localhost.
- The replay cannot show whether a local model rescues or derails a task.

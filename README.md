# SluiceRoute

An OpenAI-compatible reverse proxy, written in Go, that sends each chat request to the cheapest
model that can handle it, answers repeated questions from a semantic cache, and fails over to
another provider before the client sees a single byte.

Point any OpenAI SDK at it by changing `base_url`. One static binary, no Python sidecar.

```
client ──► SluiceRoute ──► cache hit? ── yes ──► replay answer (SSE or JSON)
                 │
                 no
                 ▼
           complexity score ──► fast tier:     small, large    (failover chain)
                            └─► frontier tier: large, backup
```

## Results

**Mixed workload on real models** (`benchmarks/livebench`, Ollama on one RTX 5060 Ti). There are 44
requests: 18 simple questions, 14 coding or design tasks, 6 paraphrases and 6 exact repeats of
earlier questions. The baseline sends everything to `qwen3:14b`. SluiceRoute can choose
`qwen3:1.7b` (fast tier) or `qwen3:14b` (frontier tier), with the semantic cache on. Prices are
set to typical hosted small/large rates ($0.15/$0.60 vs $3/$15 per 1M tokens). All requests use
temperature 0, `max_tokens` 1024 and thinking off. `qwen3:14b` graded every answer PASS or FAIL.

| | Single model | SluiceRoute |
|---|---:|---:|
| Cost | $0.202 | **$0.148 (−27%)** |
| TTFT p50 / p95 | 58 / 129 ms | **34 / 74 ms** |
| Served by | 14b × 44 | cache 12, 1.7b 20, 14b 12 |
| Judged correct | 38/44 (86%) | 34/44 (77%) |

Most of the cost comes from long answers to hard prompts, and those still go to the large model.
So the savings depend on your traffic: a higher share of repeats and simple questions saves more.
The quality gap is four answers. In one, the small model translated "good morning" as "Bonjour le
matin"; the cache then served that answer to a paraphrase and a repeat, so one mistake counted
three times. The fourth was a "compare X and Y" prompt that was routed to the small model.
A cache repeats the small model's mistakes, so check fast-tier quality on your own prompts first.
This is one run on one machine, and the judge is the baseline model itself, so treat the numbers
as an example, not a benchmark claim.

**Upstream faults** (`make bench-chaos`, offline, 1,000 streaming requests, 20% of primary
requests fail before the first token: 10% `429`, 5% `503`, 5% stall):

| Scenario | Client errors | TTFT p50 | TTFT p95 |
|---|---:|---:|---:|
| Client calls the flaky provider directly | 20.5% | 41 ms | 41 ms |
| Through SluiceRoute, healthy fallback configured | **0%** | 41 ms | 341 ms |
| SluiceRoute cache hit | 0% | 1.5 ms | 3.9 ms |

Failover costs nothing on healthy requests. A stalled request costs the TTFT deadline (300 ms
here) before the fallback answers. Streams cut **after** the first byte cannot be hidden: with an
extra 5% mid-stream drops, those 4.7% reach the client as an error event, because part of the
answer was already sent.

**Semantic cache accuracy** (`make bench-cache`, `all-minilm`, 40 paraphrase pairs and 40 near
misses such as "enable/disable 2FA", "Q3/Q4 revenue", "cancel / don't cancel"):

| Similarity threshold | Paraphrases served from cache | Wrong answers, embeddings only | Wrong answers, with guard |
|---:|---:|---:|---:|
| 0.86 | 55% | 32% | 0% |
| 0.90 (default) | 45% | 25% | 0% |
| 0.94 | 30% | 15% | 0% |

Embeddings rate "enable 2FA" and "disable 2FA" as near-identical (similarity up to 0.97). Without
a guard, a semantic cache at the usual 0.94 threshold would have given 15% of these near misses
someone else's answer. SluiceRoute rejects a semantic match when the two prompts differ in
numbers, negation, or an opposite verb pair. On this set, that removed every such wrong hit
without rejecting any real paraphrase. Near misses that differ only in an entity ("capital of
Austria" vs "Australia") are not caught by the guard; they scored at most 0.82 here, below the
threshold. Re-run the eval if you change the embedding model.

## Quickstart

```bash
ollama pull qwen3:1.7b && ollama pull qwen3:14b && ollama pull all-minilm
make run                         # builds and starts on :8080 with configs/config.example.yaml
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
reply = client.chat.completions.create(
    model="auto",  # or "fast" / "frontier" to choose the tier yourself
    messages=[{"role": "user", "content": "What does HTTP 404 mean?"}],
    stream=True,
)
```

Or the full stack with a shared Redis vector cache and Prometheus:

```bash
docker compose up --build        # router :8080, Redis :6379, Prometheus :9090
```

## How it works

**1. Cache.** Exact or semantic (`cache.mode`). A cached answer is reused only when everything
except the final user message matches exactly: requested model, system prompt, earlier turns,
and sampling parameters. So a follow-up like "and in Paris?" never matches across unrelated
conversations. The final user message is compared by embedding (any OpenAI-compatible
`/v1/embeddings` endpoint) and checked by the guard above. Requests are never cached when they
use tools, ask for `n > 1`, have `temperature` above 0.7, contain images, or send
`Cache-Control: no-cache`. Hits are replayed as valid SSE chunks or a JSON completion. Answers
are written back asynchronously after the stream finishes, so the client never waits. The
store is in-process (LRU + TTL) or Redis 8 with an HNSW index shared by all replicas.

**2. Route.** A deterministic scorer adds up named signals. Signals that raise the score: prompt
length, code blocks, SQL or schema text, reasoning words ("implement", "trade-offs", "step by
step"), multi-part lists, tool use, long conversations. Short lookup-style questions lower it.
Every decision is logged with the signals that produced it, for example
`"reasons":["reasoning:implement","reasoning:complexity"]`. A score at or above
`router.threshold` goes to the frontier tier. Task verbs ("implement", "write a script",
"design", "debug", "refactor", "prove") send a prompt to the frontier tier on their own. Softer
cues ("compare", "trade-offs", "step by step") need two together. On a separate labelled set of 50
prompts (`go run ./benchmarks/routereval`), it routes 96% as a person would, with no simple
prompt sent to the frontier tier. Routing takes about 0.3 ms for a 2 KB prompt.

**3. Fail over before the first byte.** Each tier is an ordered chain of providers. For a stream,
SluiceRoute holds the client's response until an upstream produces its first real token: text,
reasoning, a tool call or a finish reason. A role-only opening chunk doesn't count, since a
provider can send it and then stall. A `429`, a `5xx`, a dropped connection, or no token before
`ttft_timeout` moves the request to the next provider, and the client never sees it. Statuses
caused by the request itself (`400`, `413`, `422`) are returned as-is and not retried. Each
provider has a sliding-window circuit breaker that skips it while it is failing and sends one
probe after a cool-down.

**4. Account.** Every request is priced at the serving provider's configured rates, and at the
baseline provider's rates for comparison. For streams, SluiceRoute asks the upstream for usage
(`stream_options.include_usage`) and drops that extra chunk if the client didn't ask for it.

### Response headers

| Header | Values |
|---|---|
| `X-Sluice-Cache` | `HIT`, `MISS`, `BYPASS` |
| `X-Sluice-Tier` | `cache`, `fast`, `frontier` |
| `X-Sluice-Provider` | provider name that served the request |
| `X-Sluice-Failover` | `true` if an earlier provider in the chain was tried |
| `X-Sluice-Similarity` | similarity of the cached prompt, on hits |
| `X-Request-Id` | echoed or generated |

Request header `X-Sluice-Force-Tier: fast|frontier` overrides the router, as does
`"model": "fast"` or `"model": "frontier"`.

### Endpoints

`POST /v1/chat/completions` · `GET /v1/models` · `GET /healthz` (breaker states, Redis ping) ·
`GET /metrics`

Metrics include `sluice_ttft_seconds`, `sluice_requests_total`, `sluice_cache_lookups_total`,
`sluice_failovers_total`, `sluice_upstream_attempts_total{outcome}`, `sluice_cost_usd_total`,
`sluice_saved_usd_total`, `sluice_breaker_state`, and `sluice_mid_stream_errors_total`.

## Configuration

See [configs/config.example.yaml](configs/config.example.yaml). `${VAR}` is read from the
environment, unknown keys are rejected, and every problem is reported at startup.

| Key | Default | |
|---|---|---|
| `ttft_timeout` | `1500ms` | first-token deadline per streaming attempt. Raise it for local models that load on demand. |
| `request_timeout` | `120s` | deadline per non-streaming attempt |
| `tiers.fast`, `tiers.frontier` | | ordered failover chains of provider names |
| `baseline_provider` | first frontier provider | model the savings are measured against |
| `router.threshold` | `0.5` | |
| `cache.mode` | `off` | `off`, `exact`, `semantic` |
| `cache.store` | `memory` | `memory`, `redis` |
| `cache.similarity` | `0.90` | see the accuracy table above |
| `breaker.*` | 50% failures over 30s (min 5 requests), open 15s | |

## Limitations

- Routing uses rules, not a trained model. It is explainable and fast, but it will misroute some
  prompts, mostly analysis questions that have a single reasoning cue. Check
  `sluice_route_score` and the logged reasons against your own traffic.
- A cached wrong answer is served again until its TTL expires. There is no way yet to evict one
  entry or to cache only frontier-tier answers.
- The cache guard catches numbers, negation and common opposite pairs. It does not catch prompts
  that differ only in a named entity; that relies on the threshold.
- Failures after the first byte cannot be retried; the client receives an error event.
- `n > 1` is passed through and never cached. Tool calls are routed and failed over, but never
  cached.
- Prices are whatever you configure. With local models, set the hosted prices you would otherwise
  pay, so the savings reflect a real choice.

## Development

```bash
make check                        # golangci-lint + go test -race
SLUICE_TEST_REDIS_URL=redis://localhost:6379/0 go test ./internal/cache/   # Redis store tests
make bench-chaos bench-cache
go run ./benchmarks/routereval -v
go run ./benchmarks/livebench -judge     # needs a running SluiceRoute and the Ollama models
```

Tests never call a model: `internal/chaos` is a fake upstream that injects `429`s, `503`s,
stalls and mid-stream drops.

## License

MIT

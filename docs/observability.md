# Metrics and Observability

Router-Maestro exposes HTTP-layer observability for local or self-hosted
deployments. The first observability layer is intentionally narrow:

- a top-level Prometheus scrape endpoint at `/metrics`
- HTTP request counters
- HTTP request duration histograms
- low-cardinality generation transport-attempt counters
- request IDs propagated through `X-Request-ID`
- one content-free usage summary per dispatched generation request at INFO level

Generation metrics identify entry protocol, selected upstream protocol,
conversion mode, outcome, and whether semantic IR was materialized. Provider,
model, and binding names are deliberately excluded from Prometheus to prevent
unbounded labels. The usage log names the final provider and model; opt-in
audit traces include each attempted binding. The request ID connects client responses, audit
directories, and server logs. Do not infer stream success from HTTP `200`
alone: after a stream is committed, an upstream failure or unexpected EOF is
encoded in-stream and recorded as a non-success terminal outcome. Streaming
response duration is measured when the response body finishes, not when the
stream object is created.

## Scraping `/metrics`

For a local server:

```bash
curl http://localhost:8080/metrics
```

For a Docker container published on port 8080:

```bash
curl http://localhost:8080/metrics
```

For a remote HTTPS deployment:

```bash
curl https://api.example.com/metrics
```

The endpoint returns Prometheus text format. A minimal Prometheus scrape config
for a local server looks like this:

```yaml
scrape_configs:
  - job_name: router-maestro
    metrics_path: /metrics
    static_configs:
      - targets: ["localhost:8080"]
```

## Metrics Token

By default, `/metrics` is public so local Prometheus can scrape it without
sharing the Router-Maestro API key. To require a dedicated token, set
`ROUTER_MAESTRO_METRICS_TOKEN` on the server:

```bash
ROUTER_MAESTRO_METRICS_TOKEN="metrics-secret" router-maestro server start --port 8080
```

Then send the token in the `Authorization` header:

```bash
curl http://localhost:8080/metrics \
  -H "Authorization: Bearer metrics-secret"
```

The metrics token is independent from the Router-Maestro server API key. It
does not grant access to model, auth, or admin APIs.

Prometheus can send the token like this:

```yaml
scrape_configs:
  - job_name: router-maestro
    metrics_path: /metrics
    bearer_token: metrics-secret
    static_configs:
      - targets: ["localhost:8080"]
```

## HTTP Metrics

### `router_maestro_http_requests_total`

Counter for completed HTTP requests handled by Router-Maestro.

Labels:

| Label | Meaning |
| --- | --- |
| `method` | HTTP method, such as `GET` or `POST`; unknown methods are folded to `OTHER`. |
| `path_template` | FastAPI route template, such as `/api/openai/v1/models`. |
| `status` | HTTP status code as a string, such as `200`, `401`, or `500`. |

Unmatched routes use `path_template="unmatched"` so random 404 paths do not
create high-cardinality Prometheus labels.

### `router_maestro_http_request_duration_seconds`

Histogram for completed HTTP request duration. For streaming responses, the
duration includes the streamed body and is recorded after the final body frame.

Labels:

| Label | Meaning |
| --- | --- |
| `method` | HTTP method, such as `GET` or `POST`; unknown methods are folded to `OTHER`. |
| `path_template` | FastAPI route template, or `unmatched` for 404 routes. |
| `status` | HTTP status code as a string. |

Buckets are tuned for LLM proxy traffic:

```text
0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60, 120 seconds
```

### `router_maestro_generation_attempts_total`

Counter for generation transport attempts that were selected or rejected by
the shared dispatcher. One client request can increment it more than once when
a pre-commit transport attempt is retryable or statically unavailable.

Labels:

| Label | Meaning |
| --- | --- |
| `entry_protocol` | Bounded ingress protocol: `anthropic_messages`, `openai_chat`, `openai_responses`, or `gemini`. |
| `upstream_transport` | Provider binding protocol: `anthropic_messages`, `openai_chat`, or `openai_responses`. |
| `conversion_mode` | `identity` for the copy-on-write fast path or `semantic_ir` for cross-protocol conversion. |
| `outcome` | `selected`, `retryable_failure`, `unsupported`, `unrepresentable`, or `failed`. |
| `ir_materialized` | `true` only when this attempt caused the request's lazy semantic IR to be materialized; cached reuse and pre-preparation rejections report `false`. |

The metric must not gain `provider`, `model`, or `binding` labels. Use the
matching audit `attempt*.json` records when those exact identities are required.
An identity attempt reporting `ir_materialized="true"` is therefore a useful
canary for a fast-path regression, even after an earlier cross-protocol attempt.

## Request IDs

Router-Maestro accepts an inbound `X-Request-ID` header when it matches
`[A-Za-z0-9._:-]{1,128}`. If the client does not provide one, or provides an
invalid value, the server generates a request ID. The same accepted or generated
value is:

- stored on the request for route and middleware code
- written to request entry and exit logs
- returned to the client in the `X-Request-ID` response header

This includes framework-generated 500 responses. When reporting a failed
request, include the `X-Request-ID` value from the response so operators can
find the matching server logs.

Example:

```bash
curl http://localhost:8080/api/openai/v1/models \
  -H "Authorization: Bearer sk-rm-..." \
  -H "X-Request-ID: req-debug-001" \
  -i
```

## Request usage logs

At INFO level, `router_maestro.usage` writes one `Request usage:` line when a
generation request finishes or is cancelled. This uses the normal log handlers
and file rotation. It does not require audit tracing, a database, or any extra
model calls. For example, to separate Copilot traffic from a personal provider:

```bash
rg 'Request usage: .* provider=github-copilot ' ~/.local/share/router-maestro/logs/router-maestro.log*
rg 'Request usage: .* provider=deepseek ' ~/.local/share/router-maestro/logs/router-maestro.log*
```

Example (one log message):

```text
Request usage: request_id=req-1 client=dsh protocol=openai_responses stream=1 provider=deepseek model=deepseek-flash upstream=openai_responses attempts=1 status=200 result=completed input_tokens=1000 cached_tokens=900 cache_write_tokens=- output_tokens=800 reasoning_tokens=200 total_tokens=1800 elapsed_ms=2000.0 e2e_tps=400.00
```

- `protocol` is the incoming API; `upstream` is the selected transport.
  `provider` and `model` are the routed provider and upstream model ID, not the
  client's alias. If dispatch fails, they identify the last attempted route
  or `unknown` if none ran. `attempts` counts generation execution attempts,
  not internal authentication retries or Auto classifier calls.
- `client` is a **hint**, not authenticated identity. Clients can send
  `X-Router-Maestro-Client: hermes` (allowed: `hermes`, `dsh`, `codex`,
  `openclaw`, `claude-code`). Otherwise RM checks for DSH header names and
  known `Originator` or `User-Agent` products. Generic SDKs may show `unknown`.
  Summaries do not include raw headers, session IDs, prompts, outputs, tool
  arguments, or error bodies. Use opaque, non-sensitive request IDs.
- `status` is the HTTP status, `result` reports completion, failure,
  cancellation, incomplete output or unexpected EOF. `-` means unavailable,
  **not zero**. Partial streams may only have preliminary counters.
- Token fields use the **upstream** convention. OpenAI-style `input_tokens`
  includes cache reads; native Anthropic Messages reports ordinary input,
  cache reads and cache creation separately. Do not add cached or reasoning
  tokens to totals blindly. Repeated snapshots replace earlier values.
  Counts cover the final response, not prior failed attempts or classifier
  usage; this is an operational log, not a billing ledger.
- `elapsed_ms` spans request context creation through finalization, including
  routing, retries and time to first token. `e2e_tps` is output tokens divided
  by that duration in seconds, **not** peak decoding speed.

This covers dispatched Chat, Responses, Messages and Gemini generation
(streaming and non-streaming) and direct OpenAI Decisions calls. Decisions
forwards bytes unchanged and only inspects successful JSON responses up to
256 KiB for counts. Health checks, model lists, token counting and requests
rejected before dispatch do not produce usage summaries.

## Request Lifecycle and Audit Traces

Every inference and token-count request receives one request context. It binds
the request ID to an immutable runtime configuration revision and Router
generation, owns the optional audit trace, records the semantic terminal
outcome separately from the wire HTTP status, and releases resources only
after the final ASGI response-body frame or cancellation. The five streaming
protocol encoders additionally use the guard pipeline; non-stream routes share
the lifecycle/audit context without pretending to be streaming pipelines.

Enable audit traces with `ROUTER_MAESTRO_TRACE=1` or
`audit.enabled: true` in `priorities.json`. The directory
`~/.local/share/router-maestro/traces/{request_id}/` can contain:

| Artifact | Meaning |
|---|---|
| `inbound.json` | Redacted inbound request |
| `upstream.json`, `upstream_2.json`, ... | Each upstream request attempt, in order |
| `upstream_resp.json`, `upstream_resp_2.json`, ... | Upstream responses that were obtained, in order |
| `attempt.json`, `attempt_2.json`, ... | Selected provider/model/binding plus entry protocol, upstream transport, conversion mode, outcome, and IR materialization state |
| `outbound.json` | Wire status, duration, transport termination, response status, incomplete details, and safe terminal error |

The set is dynamic. An early validation failure can have no upstream file; a
fallback or authentication retry can have several. Upstream request and
response observations are numbered independently because a failed request may
produce no response. The recognized `Authorization`, `X-API-Key`, and
`X-Goog-API-Key` headers and common credential-shaped payload keys are redacted
before asynchronous disk writes. Treat traces as sensitive debugging data
anyway because prompts, model output, and unrecognized application-specific
headers can contain private data.

Copilot streaming requests record successful upstream responses with a
`stream_summary` without consuming SSE data. Non-2xx responses instead retain
the HTTP error body in `upstream_resp*.json`, including each authentication
retry. JSON bodies use the same recursive credential redaction as requests;
unparseable or binary bodies retain only their byte count. A failed body read
records only the exception class and preserves the upstream status. Ordinary
server logs and public error responses do not expose these raw bodies.

For a pre-stream HTTP 400, correlate `X-Request-ID`, inspect the matching
`upstream_resp*.json` error code/message/parameter, then compare `inbound.json`
and `upstream*.json`. Do not infer the cause from the public generic
`Copilot API error: 400` message or from the most recently modified trace.

## Troubleshooting

### `/metrics` returns 401

`ROUTER_MAESTRO_METRICS_TOKEN` is set on the server. Send the same value with
`Authorization: Bearer <token>`.

Do not use the Router-Maestro server API key unless you deliberately set the
metrics token to the same value. The two tokens are independent.

### Random 404 paths are increasing

Use the `unmatched` label to watch aggregate 404 volume:

```promql
sum(rate(router_maestro_http_requests_total{path_template="unmatched"}[5m]))
```

Random request paths should not appear as `path_template` label values. If they
do, treat it as a label-cardinality bug.

### Clients report 401 responses

Check the authenticated API route labels:

```promql
sum by (path_template) (
  rate(router_maestro_http_requests_total{status="401"}[5m])
)
```

401s usually mean the client sent the wrong Router-Maestro server API key. Run:

```bash
router-maestro server show-key
```

Then compare it with the key configured in the client.

### Clients report 5xx responses

Start with status and route labels:

```promql
sum by (path_template, status) (
  rate(router_maestro_http_requests_total{status=~"5.."}[5m])
)
```

Then ask the client for the `X-Request-ID` response header and search the
server logs for that request ID.

For streaming requests, also inspect the protocol's final SSE event and the
matching `outbound.json`. HTTP `200` can accompany `unexpected_eof`, failed, or
cancelled terminal semantics after commitment.

### Requests are slow

Use the duration histogram by route:

```promql
histogram_quantile(
  0.95,
  sum by (le, path_template) (
    rate(router_maestro_http_request_duration_seconds_bucket[5m])
  )
)
```

This shows Router-Maestro HTTP-level latency. Provider-specific latency and
streaming-phase histograms are not currently exposed as Prometheus labels; use
request-linked audit records when exact provider/model/binding diagnosis is
required.

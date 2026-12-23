# API Translation Layer - Router-Maestro

## Overview

Router-Maestro separates the ingress protocol, model route, and provider
transport. Anthropic Messages, OpenAI Chat, OpenAI Responses, and Gemini
generation requests enter one dispatcher. The current provider bindings expose
Anthropic Messages, OpenAI Chat, or OpenAI Responses upstream, producing a 4×3
generation matrix.

```
thin route -> RequestEnvelope -> model candidates -> ProviderHandler
           -> TransportPlan -> identity wire path or lazy Semantic IR
           -> provider binding -> response/event bridge -> ingress encoder
```

`RequestEnvelope` retains the raw JSON and only performs a shallow manifest
inspection for model, stream mode, capabilities, and continuation affinity. If
ingress and binding protocols match, request and response handling use a
copy-on-write identity path and semantic IR is never materialized. A
cross-protocol attempt decodes one typed `SemanticRequest` lazily; later
eligible attempts share that immutable instance. Streaming conversions decode
and encode `SemanticEvent` values per frame instead of buffering a complete
response.

Routing and translation are independent decisions. `GenerationRoutePlan`
contains provider/model candidates only; it never freezes a protocol
conversion. `ProviderHandler` owns binding availability and transport order.
`TransportPolicy` defines the shared default protocol chains:

| Ingress | Default protocol candidates, when declared and supported |
|---|---|
| OpenAI Responses | Responses → Chat |
| Anthropic Messages | Messages → Responses → Chat |
| OpenAI Chat | Chat |
| Gemini | Gemini → Chat (no bundled Gemini-native transport yet) |

Capability fallback and failure recovery are separate. Missing bindings,
negative model capability metadata, unsupported execution modes, and inexact
conversions skip an unusable candidate before I/O. A retryable upstream failure
does **not** permit changing transports by default; `recover_retryable_errors`
is a separate provider opt-in. `recover_request_rejections` controls retries
after adapter option/unsupported-operation rejections. A retryable failure can
still use the independently configured model fallback policy. Transport changes
never consume the model fallback limit. The first valid upstream stream frame
commits the candidate and forbids transport or model replay.

DeepSeek uses these shared chains with both failure-recovery flags disabled.
Chat, Responses, and Messages prefer matching raw identity bindings, while
Gemini converts to Chat. If a model explicitly lacks a native transport,
capability fallback is possible; a failed native DeepSeek attempt is never
retried through another DeepSeek protocol.

DeepSeek context-window rejections are a separate client-recovery signal, not
a transport fallback. Router-Maestro recognizes only the bounded, structured
DeepSeek `invalid_request_error` shape and emits the safe OpenAI-compatible
`context_length_exceeded` code plus
`X-Router-Maestro-Error-Signal: context_window_exceeded`. Upstream request token
counts are not returned. DSH can use that classification to compact and retry
the same native Chat route.

DeepSeek's OpenAI-compatible file lifecycle is also exposed as an identity
proxy at `POST/GET /api/openai/v1/files` and
`GET/DELETE /api/openai/v1/files/{file_id}`. It forwards the multipart body or
query unchanged while replacing Router-Maestro authentication with the
server-side DeepSeek credential. These routes are declared by the DeepSeek
plugin, not the main application; `/api/providers/deepseek/v1/files` and its
`/{file_id}` child provide provider-qualified aliases. Files belong to that
credential's namespace, so file operations never enter model routing or
cross-provider fallback. All aliases use the same authentication and lifecycle
boundary.

OpenAI's Decisions API is exposed as an identity proxy at
`POST /api/openai/v1/decisions`. `model` must be provider-qualified: the prefix
selects the provider and is removed before forwarding, and the rest of the JSON
body (`input`, `questions`, prompt caching options) is forwarded unchanged with
that provider's server-side credential.

| `model` | Upstream |
|---|---|
| `github-copilot/gpt-6-luna-decisions` | Copilot `/v1/decisions` |
| `openai/gpt-6-luna` | OpenAI `/decisions` |

Copilot exposes Decisions under its own catalog ID `gpt-6-luna-decisions`
(`capabilities.type: "decisions"`), not under `gpt-6-luna`, and requires a
`name` on every question. The `Decision` response, upstream errors,
`retry-after`, and `x-ratelimit-*` headers return unchanged, with one exception:
a Copilot 401/403 goes through the shared Copilot auth policy, which re-mints
the token and retries once. If the retry is also rejected, the client receives
Router-Maestro's own authentication error with the same status; the upstream
body and headers are not forwarded. The route does not use priority routing or
fallback. A model ID that is not a valid `provider/model` reference (bare,
empty segments, surrounding whitespace) returns 400, an unknown provider 404,
and a provider without Decisions support 501. Requests are traced like other
inference routes when `ROUTER_MAESTRO_TRACE=1` or `audit.enabled` is set.

| Ingress | Preferred Copilot transports |
|---|---|
| Anthropic Messages | Messages → Responses → Chat |
| OpenAI Chat | Chat → Responses → Messages |
| OpenAI Responses | Responses → Chat → Messages |
| Gemini | Chat → Responses → Messages |

Provider registrations remain narrower than this dispatcher matrix: Copilot
and DeepSeek register all three bindings, Anthropic registers Messages, and
OpenAI registers Chat and Responses. Custom OpenAI-compatible providers register
Chat by default and opt into Responses with `options.responses: true`.
Copilot, Anthropic, and OpenAI-compatible providers explicitly enable extended
compatibility paths so existing clients can still call models with a different
native protocol. Copilot also explicitly retains retryable-error transport
recovery. Legacy bindings retain the previous compatibility/recovery policy.
There is no Gemini-native provider yet. Gemini
`generateContent` and `streamGenerateContent` still use the shared dispatcher,
while Gemini and Anthropic token-count endpoints remain separate
native-count/estimator operations. The standard Anthropic count route calls the
selected provider's `count_tokens` capability; it does not inspect provider names
or access their credentials directly.

Provider/model selection remains independent of plugin registration and protocol
translation. See [Provider Plugins](provider-plugins.md) for the registration,
request-hook, codec-option, endpoint, and lifecycle contracts.

### Native web search

The [server search setting](configuration.md#native-web-search) selects a
[connected retrieval provider](provider-plugins.md#standalone-search-and-page-retrieval)
separately from model routing. It receives structured queries with domain and
recency filters. The DeepSeek adapter converts those filters into its own
search operators and sends
`POST /v1/tools/search` with `query`, `count` and `need_content: false`, or
`POST /v1/tools/fetch` with `url`. Only the provider's credentials travel
upstream. The retrieval step makes no model call and does not retry against
a different provider. HTTP 503 indicates that retrieval is disabled or the
selected provider is unavailable, unauthenticated or lacks a required capability.

#### DeepSeek Harness

DSH 0.3.0-rc.1 has two search modes. [Configure the search provider](configuration.md#dsh-search)
independently of the conversation model.

| DSH operation | Request to Router-Maestro | Result |
| --- | --- | --- |
| DeepSeek server-side search | `POST /api/anthropic/v1/messages` with `web_search_20250305` | Native Messages blocks and citations |
| DeepSeek Search API | `POST /api/anthropic/v1/tools/search` or `POST /v1/tools/search` | `results` with URL, title, snippet, summary and nullable date |
| DeepSeek Fetch API | `POST /api/anthropic/v1/tools/fetch` or `POST /v1/tools/fetch` | Page `title` and Markdown `content` |

For server-side search, DSH creates a separate Messages request. With a
DeepSeek model, the native binding forwards the tool declaration and preserves
`server_tool_use`, `web_search_tool_result`, text citations and usage. The
standalone setting has no effect on this model call. Router-Maestro does not
interpret client functions named `web_search` as requests to search.

The two standalone operations accept the JSON bodies sent by DSH. Search
requires a nonblank `query` of at most 10,000 characters. `count` defaults to
10 and must be between 1 and 50. Omit `need_content` or set it to `false`.
Router-Maestro discards `ori_question`, duplicate URLs and unsafe result
links. Fetch accepts a single public HTTP(S) `url` up to 8,192 characters.
All paths require the Router-Maestro key. Errors under `/api/anthropic`
use Anthropic error envelopes. The root tool paths use OpenAI-compatible errors.

#### Codex and Antigravity

**Codex.** The authenticated endpoint `POST /api/openai/v1/alpha/search`
implements the standalone [Codex request and response types](https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/codex-api/src/search.rs).
The following example uses one of the eight operations permitted across
`commands.search_query`, `commands.open` and `commands.find` in a request.

```json
{
  "id": "example-session",
  "model": "github-copilot/gpt-6-luna",
  "commands": {"search_query": [{"q": "Python releases", "domains": ["python.org"]}]},
  "settings": {"external_web_access": true}
}
```

The result contains model-readable `output` and structured `results` with
`ref_id`, URL, title and snippet. Pass the same session `id` and the returned
`ref_id` to `open` or `find`. Both also accept an HTTP(S) URL. A reference
from one provider cannot be opened through a different provider. References
expire after 30 minutes, with a maximum of 4,096 per process. Use sticky routing
across replicas or use URLs directly. A restart invalidates existing references.
A page read returns numbered Markdown lines. Find operates on the full page
before clipping the matching excerpts. Output size follows approximate character
budgets for the requested length and token allowance.

Only explicit live access (`true` or `"live"`) is supported. Domain lists
intersect with allowed domains, and blocked domains take priority. The adapter
applies these filters to search results and requested page URLs. Fetch runs
through the selected provider and follows its access policies. Unsupported commands fail before
retrieval. A successful empty search returns an empty list.

**Antigravity.** A standalone Gemini `googleSearch` with one user text part
returns up to five source summaries, falling back to snippets or titles.
`groundingMetadata` on the candidate carries `webSearchQueries`,
`groundingChunks` and `groundingSupports` with UTF-8 byte offsets.
The streaming method returns one SSE event after retrieval. This is an
excerpt response for the client's search tool. Mixed tools, multi-turn
history and generation options on that request are rejected. Ordinary
Gemini generation and Responses tool handling keep their existing paths.

### Reasoning continuation capsules

Responses reasoning state that must cross an Anthropic or Gemini boundary is
sealed as `rmr1.<key-id>.<payload>` with AES-256-GCM. Anthropic
`thinking.signature`/`redacted_thinking.data` carry the capsule directly. Gemini
`thoughtSignature` carries standard Base64-encoded capsule bytes, as required
by Gemini's JSON bytes format; request inspection and decoding unwrap that
encoding before capsule validation, tolerating missing padding and line breaks.
Legacy unencoded `rmr1...` Gemini carriers remain accepted for existing
conversations. Native Gemini signatures pass through unchanged, while Google's
documented validator placeholders (`skip_thought_signature_validator`,
`context_engineering_is_the_way_to_go`) carry no state and do not make a request
an opaque continuation. Request inspection reads only part-level
`thoughtSignature` values, never tool arguments or results.

A Gemini response carries a capsule on its thought part and repeats it on the
first following unsigned `functionCall`, where Gemini itself places the state
of a function-calling step; clients such as gemini-cli drop thought parts from
history but keep call signatures. On replay, a capsule on a `functionCall` is
restored as that step's reasoning state, and a repeated capsule collapses into
one. A signature on a model text part (where Gemini 3 signs a turn without
function calls, and where some clients move a dropped thought part's
signature) is read the same way. Returning through a compatible Responses binding restores the original
reasoning item; when the client replayed only the carrier without the summary
text, the authenticated raw item is replayed as-is, while echoed summary text
must still match it. Anthropic Messages bindings record their binding
provenance, so signed thinking blocks can be sealed for Gemini clients and
replay with their complete streamed thinking text.

Standard Chat has no reliable opaque continuation
slot, so such a request is not eligible for generic Chat fallback. Copilot Chat
is the narrow exception: its provider-private `reasoning_opaque` field is
captured only on a cross-protocol attempt, sealed into a capsule, and replayed
only to the exact Copilot provider/model/Chat binding that produced it.

When a Gemini client switches between `gemini-*` models on the same
opaque-reasoning Chat binding, the dispatcher authenticates every capsule
before routing. It keeps visible text, tool calls and results, removes
other models' reasoning from the translated history and rechecks any state
belonging to the selected model. This also works after several model switches
and through aliases. Auto routing, provider changes, transport changes and
other ingress protocols retain strict continuation affinity. A corrupted
capsule fails even if its model is no longer selected.

Capsules and `previous_response_id` establish provider/model/transport
affinity. Unknown keys, tampering, version errors, or provenance mismatch fail
closed before provider I/O. Keys, capsule plaintext, and restored provider state
must not be logged. Deployment and rotation requirements are documented in
`docs/deployment.md`.

### Gemini tool-call identifiers

Gemini `functionCall.id` and `functionResponse.id` identify the same tool
invocation. The Gemini runtime maps these values only to semantic `call_id`,
not the separate Responses output-item `id`. This preserves Chat
`tool_calls[].id`/`tool_call_id` on replay, including parallel calls to the same
function whose results arrive in a different order. Missing Gemini IDs retain
the existing generated-ID and unambiguous-name matching behavior. A
`functionResponse.name` that matches a prior call in the same request is implied
by that call, so the tool loop is also representable on Responses and Messages
transports; an unmatched result keeps its name for Gemini replay. A
`functionResponse` is a tool result in either content role: Gemini accepts it in
a `model` content, which Antigravity sends, and it decodes to the same tool
message as one in a `user` content. Streaming
Chat calls use their per-call `tool_index` when no semantic `output_index` is
present, so parallel argument fragments remain in separate buffers. Upstreams
that omit `index` or reuse it for every call start a new buffer whenever a new
call ID arrives; for Responses and Messages, whose output indices identify one
item, a changed call ID remains a protocol error.

### Gemini tool result images

Antigravity can return a JPEG or PNG from `read_file` in
[`functionResponse.parts`](https://ai.google.dev/api/generate-content#FunctionResponse).
Router-Maestro keeps the structured `response` and the ordered media together
under the same call ID. An empty array has the same effect as omitting
`parts`. Each attachment holds one `inlineData` or `fileData` object.

Chat receives the JSON in a text `tool` message. After all consecutive tool
results, the images follow in one `user` message as data URLs. When multiple
calls supply images, a `tool_call_id` label precedes each group. Responses
and Messages keep the images in the corresponding `function_call_output`
or `tool_result`. Image names appear next to their images so a `$ref` in
the JSON can still identify them.

The image's `mediaResolution.level` overrides the hint on its enclosing part.
Chat and Responses use `low` for low resolution, `high` for high or ultra high,
and `auto` for medium or unspecified. Messages uses its own image sizing.
Gemini replay retains the original levels and display names. Router-Maestro
does not fetch Gemini file references. An upstream transport that cannot
represent an attachment is skipped before sending the request.

### Gemini client history and streaming

Gemini clients replay model turns differently from how a stream delivered them.
google-genai chat sessions (`client.chats`, `ai.chats`) record one model content
per streamed chunk and keep a turn only when every chunk has a candidate with
non-empty parts. Router-Maestro therefore never emits a candidate-less usage
chunk: usage rides on the finishing chunk, which carries the final function
calls or, otherwise, one empty text part. On request decoding, consecutive model
contents form one assistant turn, streamed thought text is rejoined with the
signature-only part that follows it, and redundant empty text parts are
removed. Semantic `output_index` values are source item or content-block
positions, not Gemini candidates, so they never reject a streamed text or
reasoning part.

Gemini 3 `thinkingConfig.thinkingLevel` (`MINIMAL`, `LOW`, `MEDIUM`, `HIGH`,
`XHIGH`; case-insensitive, and any other Router-Maestro effort tier such as
`max`) is an effort tier: it reaches Chat as `reasoning_effort`,
Responses as `reasoning.effort`, and Messages as `output_config.effort`, subject
to the target model's advertised tiers. `THINKING_LEVEL_UNSPECIFIED` leaves the
effort to the model. Like the Gemini API, a request cannot combine
`thinkingLevel` with `thinkingBudget`; `thinkingBudget: -1` remains adaptive
thinking and `0` disables it.

---

## Translation Paths

The functions named below remain compatibility facades for legacy DTO call
sites and reducers. Dispatcher traffic uses the corresponding protocol runtime
and semantic codecs; `ChatRequest` and `ResponsesRequest` are no longer the
core cross-protocol IR.

### Path 1: Anthropic → Internal (Request Inbound)

**Function:** `translate_anthropic_to_openai()` in
`src/router_maestro/server/translation.py`

| Anthropic Field | Internal (ChatRequest) Field | Transformation |
|---|---|---|
| `model` | `model` | Preserved exactly for capability-aware Router resolution |
| `messages` | `messages` | Content blocks → role-based messages (see below) |
| `system` | System `Message` | String or TextBlock list → single system message, sanitized |
| `max_tokens` | `max_tokens` | Passthrough |
| `temperature` | `temperature` | Passthrough |
| `stream` | `stream` | Passthrough |
| `tools` | `tools` | `input_schema` → `parameters`, wrapped in `{"type":"function","function":{...}}` |
| `tool_choice` | `tool_choice` | `auto`→`"auto"`, `any`→`"required"`, `tool`→`{"type":"function",...}` |
| `thinking.type` | `thinking_type` | Extracted directly |
| `thinking.budget_tokens` | `thinking_budget` | Extracted directly |
| `output_config.effort` | `reasoning_effort` | Extracted directly; replaces adaptive budgets only |
| `top_p`, `top_k` | Typed request options | Preserved for providers that support them |
| `stop_sequences` | `stop_sequences` | Preserved and translated to provider-native stop syntax |
| `metadata` | `metadata` | Preserved when the target provider accepts metadata |

When `output_config.effort` is present with adaptive thinking, Router-Maestro
clears the internal `thinking_budget` before provider routing. Manual
`thinking.type="enabled"` retains its required `budget_tokens` alongside effort
when sufficient output-token headroom exists. Without effort, the existing budget
fallback remains: client `budget_tokens`, per-model server budget, then the server
default for an explicit thinking request.
Adaptive budgets may be used internally for provider effort mapping, but
Anthropic-native payloads always serialize adaptive thinking as
`{"type":"adaptive"}` without `budget_tokens`.

#### Message Translation Details

**User messages** (`_handle_user_message`):
- String content → `Message(role="user", content=text)`
- Content blocks are split:
  - `tool_result` → `Message(role="tool", tool_call_id=...)`
  - `text` → included in user message
  - `image` (base64) → OpenAI `image_url` format
  - `document` → preserved as an OpenAI-compatible file/image content part
  - `tool_reference` → skipped (logged)

`thinking` is not a valid Anthropic user content block and is rejected by the
request schema rather than being folded into user text. Images and documents
inside `tool_result.content` cannot remain on an OpenAI `tool` message, so they
are preserved in a follow-up multimodal user message after the tool result.

#### Cross-protocol tool-result error projection

Anthropic `tool_result.is_error` is retained in the semantic IR. OpenAI
Responses `function_call_output` and OpenAI Chat `tool` messages have no
equivalent error flag, so cross-protocol encoders place the flag and the
ordinary encoded tool output in a Router-Maestro-owned JSON content envelope:

```json
{
  "$router_maestro": {"type": "tool_result", "version": 1},
  "is_error": true,
  "output": "command failed"
}
```

For Responses, the serialized envelope is the `function_call_output.output`
string. For Chat, it is the tool message's `content` string. Decoding either
form restores the original `ToolResult`, including `is_error`, content, call ID,
and its order relative to surrounding messages. This makes Anthropic tool
history portable through a Responses or Chat attempt and back through a later
protocol conversion.

Ordinary successful tool outputs keep their existing wire form. If literal
non-error output would itself parse as a Router-Maestro tool-result envelope,
the encoder wraps it with `is_error: false`; decoding removes only the outer
projection and preserves the literal value. A recognized marker with an unknown
`version` is rejected at the tool-output path before provider I/O. The decoder
does not guess a future format or silently reinterpret it as either success or
failure. A failed Responses tool result whose output requires multiple content
blocks is also rejected before provider I/O, because wrapping the array as text
would lose its multimodal wire semantics.

Responses namespace tool definitions remain typed in semantic IR. A
function-only Chat transport receives a reversible, length-checked function
name and Router-Maestro restores the namespace on returned calls. Copilot Grok
uses the same projection inside its Responses binding because that upstream
currently rejects `type: "namespace"` even though ordinary function tools work.

**Assistant messages** (`_handle_assistant_message`):
- `text` blocks → concatenated into `content`
- `thinking` blocks → omitted from legacy OpenAI assistant history; replaying
  hidden reasoning as visible content would corrupt the conversation
- `tool_use` blocks → OpenAI `tool_calls` format:
  ```
  Anthropic: {"type":"tool_use","id":"...","name":"...","input":{...}}
  OpenAI:    {"id":"...","type":"function","function":{"name":"...","arguments":"JSON string"}}
  ```

**System prompt** (`_sanitize_system_prompt`):
- Removes `x-anthropic-billing-header` lines (Claude Code adds these; Copilot rejects them)

#### Model Identity Preservation (`_translate_model_name`)

| Input | Output | Rule |
|---|---|---|
| `claude-sonnet-4-20250514` | `claude-sonnet-4-20250514` | Preserve concrete dated identity |
| `claude-haiku-4-5-20251001` | `claude-haiku-4-5-20251001` | Preserve punctuation and date |
| `anthropic/claude-opus-4.6` | `anthropic/claude-opus-4.6` | Preserve provider scope |

Undated names can still be resolved as aliases by the Router. Translation does
not collapse a concrete dated/versioned ID before the Router selects a catalog
entry and snapshots its capabilities.

---

### Path 2: Internal → Anthropic (Response Outbound, Non-Streaming)

**Function:** `build_anthropic_response()` in
`src/router_maestro/server/protocols/anthropic_reducer.py`

| Internal / OpenAI Field | Anthropic Field | Transformation |
|---|---|---|
| `choices[0].message.content` | `content[]` (TextBlock) | Wrapped in `{"type":"text","text":"..."}` |
| `choices[0].message.tool_calls` | `content[]` (ToolUseBlock) | Each becomes `{"type":"tool_use","id":"...","name":"...","input":{}}` |
| `choices[0].finish_reason` | `stop_reason` | `stop`→`end_turn`, `length`→`max_tokens`, `tool_calls`→`tool_use` |
| `usage.prompt_tokens` | `usage.input_tokens` | Renamed |
| `usage.completion_tokens` | `usage.output_tokens` | Renamed |

The returned `model` is the provider-qualified model that actually executed the
request. An internal refusal is mapped to a text block here because Anthropic
Messages has no refusal content-block type; it remains typed on OpenAI Chat and
Responses boundaries.

---

### Path 3: OpenAI → Internal (Request Inbound, Passthrough)

**File:** `src/router_maestro/server/routes/chat.py`

OpenAI requests map almost directly to `ChatRequest`. Core and semantic options
are explicitly typed rather than merged into an unrestricted payload map:

```python
ChatRequest(
    model=request.model,
    messages=[Message(role=m.role, content=m.content) for m in request.messages],
    temperature=request.temperature,
    max_tokens=request.max_tokens,
    stream=request.stream,
    tools=request.tools,
    tool_choice=request.tool_choice,
    top_p=request.top_p,
    frequency_penalty=request.frequency_penalty,
    presence_penalty=request.presence_penalty,
    stop=request.stop,
    user=request.user,
    reasoning_effort=request.reasoning_effort,
)
```

Providers validate the complete request before execution. An accepted option is
forwarded or translated. A semantic option the selected model/provider cannot
represent is rejected with an OpenAI `invalid_request_error` and HTTP 400; it is
not silently omitted and does not trigger model fallback.

Omission is also part of the contract. If Chat, Responses, or Gemini omits
`temperature`, the internal value remains `None` and provider payload builders
leave the key out. An explicit value such as `1.0` remains present. Copilot Chat
forwards it, but Copilot Responses rejects any explicit temperature with a typed
OpenAI HTTP 400 before opening either a non-streaming or streaming response.

OpenAI Responses accepts only `reasoning.effort` in Phase 1. An empty reasoning
object is a no-op. `reasoning.summary` and any unknown sibling are rejected with
an OpenAI `invalid_request_error` whose parameter identifies the exact field;
streaming validation occurs before SSE commitment.

### Terminal and HTTP Semantics

Transport termination and response semantics are independent. Router-Maestro
records whether a provider ended with an explicit terminal, unexpected EOF,
client cancellation, or exception, separately from whether the response was
completed, incomplete, failed, cancelled, or unknown. Only an explicit
`completed` terminal is success; a clean EOF without a terminal is
`unexpected_eof`.

| Boundary | HTTP behavior | Protocol behavior |
|---|---|---|
| Validation, routing, provider open, or primed first-chunk failure before the route returns SSE | Entry-protocol non-2xx JSON error | No success SSE terminal is emitted |
| Failure after the response has started | HTTP status remains committed (normally `200`) | Exactly one protocol-native error/incomplete terminal; no fallback or replay |
| Explicit incomplete terminal | HTTP `200` | Preserve the protocol's incomplete/length terminal |
| Clean provider EOF without an explicit terminal | HTTP `200` after commitment | Encode `unexpected_eof` as a non-success in-stream terminal |
| Downstream disconnect | Already-committed status if any | Record cancellation and finalize resources; do not manufacture success |

All shared-dispatcher streams open and prime the first valid provider frame
before returning their HTTP stream response, so an early open/first-frame
failure can still be non-2xx. After commitment, idle streams receive a
keepalive every 5 seconds. The Anthropic stream uses a protocol `ping` event.
The Gemini stream uses a blank-line block: the Gemini SDKs reject SSE comments
(go-genai, which Antigravity uses, fails with `invalid stream chunk: :
keepalive`) but skip empty blocks. Other routes use an SSE comment. All
protocols encode later failures in-stream
without transport or model replay. The Anthropic beta alias has the same
behavior as the stable path.

Native OpenAI Responses status is part of the response body, not a replacement
HTTP status. Non-stream `status: "incomplete"`, `"failed"`, or `"cancelled"`
remains HTTP `200`; streaming uses `response.incomplete` or `response.failed`
(with response status `failed`/`cancelled`) and also remains HTTP `200` once
started. The Chat/Anthropic/Gemini non-stream bridges cannot represent a native
failed/cancelled Responses result, so they return their own protocol-native
error envelope rather than a false success.

---

### Path 4: Internal → Anthropic (Response Outbound, Streaming)

**Reducer:** `AnthropicReducer` in
`src/router_maestro/server/protocols/anthropic_reducer.py`

The reducer owns an `AnthropicStreamState` and translates canonical
`ChatStreamChunk` values into Anthropic SSE events:

```
OpenAI chunk: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}
                ↓
Anthropic events:
  event: message_start        (first chunk only)
  event: content_block_start  (when new block begins)
  event: content_block_delta  (text_delta or input_json_delta)
  event: content_block_stop   (when block ends)
  event: message_delta        (on finish_reason, includes usage)
  event: message_stop         (terminal event)
```

**State tracking:**
- `message_start_sent` — ensures `message_start` is sent exactly once
- `content_block_index` — tracks current Anthropic content block index
- `content_block_open` — whether a block is currently open
- `tool_calls` — maps OpenAI tool_call index to Anthropic block index
- `estimated_input_tokens` — pre-calculated token estimate for `message_start`
- `last_usage` — tracks latest usage from any chunk for accurate final reporting

**Token accuracy:** Prefers actual API tokens when available; falls back to estimated tokens for `message_start` event.

---

### Path 5: Internal → Provider (Outbound to Upstream API)

Each provider translates `ChatRequest` differently:

#### GitHub Copilot (`providers/copilot.py`)
```python
payload = {
    "model": request.model,
    "messages": messages,
    "stream": True/False,
}
# Conditional fields:
if request.temperature is not None: payload["temperature"] = request.temperature
if request.max_tokens is not None: payload["max_tokens"] = ...
if request.tools: payload["tools"] = ...
if request.tool_choice: payload["tool_choice"] = ...
# Reasoning effort is resolved by the provider's outbound contract
# (CopilotOutboundContract.resolve_reasoning). See "Reasoning-Effort
# Resolution" below.
resolution = provider.outbound_contract.resolve_reasoning(
    model=request.model,
    reasoning_effort=request.reasoning_effort,
    thinking_budget=request.thinking_budget,
    catalog_effort_values=provider._catalog_effort_values(request.model),
    operation=Operation.CHAT,
)
if resolution.effort is not None:
    payload["reasoning_effort"] = resolution.effort
```

#### Anthropic Native (`providers/anthropic.py`)
- Converts OpenAI-format messages back to Anthropic format
- Extracts system message → `system` parameter
- Adds `thinking` config if `thinking_type` is enabled/adaptive
- Sends `output_config.effort` when explicit effort is present, omitting an
  adaptive budget while retaining the budget required by manual enabled thinking
- Otherwise uses the budget fallback format:
  `{"type":"enabled","budget_tokens":16000}`

The Copilot Messages binding preserves a valid `output_config.effort`; other
explicit fields pass through only when its outbound contract can represent
them, otherwise validation returns an Anthropic `invalid_request_error` and
HTTP 400 before provider or SSE commitment. Explicit effort removes only an
adaptive `thinking.budget_tokens`; manual enabled thinking
keeps its required budget before forwarding when `budget_tokens < max_tokens`.
If enabled thinking omits `budget_tokens`, the configured server default is used.
Present `max_tokens` and `thinking.budget_tokens` values must be positive,
non-boolean integers; malformed requests receive an Anthropic
`invalid_request_error` before native completion token refresh or completion I/O.
When the Copilot model catalog advertises an effort allowlist, an unavailable
request is mapped only to the highest supported tier below it. Router-Maestro
never substitutes a higher tier; if no supported tier is at or below the
request, validation returns an Anthropic HTTP 400 before provider I/O.
Effort ordering is `minimal < low < medium < high < xhigh < max`. `minimal` is
an explicit request/catalog tier with no implicit `thinking.budget_tokens`
equivalent: budget conversion still begins at `low=1024`, and smaller positive
budgets are rejected instead of being guessed as `minimal`. Unknown tier names
remain invalid rather than being treated as a request for the largest catalog
tier. Copilot catalogs may additionally advertise the provider-owned sentinel
`none`; Router-Maestro preserves verified support in model capability metadata.
`off` and `none` are disabled-reasoning request aliases on the OpenAI routes,
not positive thinking-budget tiers, and are ignored by exact/downward tier
selection for native Messages. An allowlist containing only
`none` therefore cannot satisfy a positive reasoning-effort request. Other
unknown catalog strings remain strict upstream-protocol errors.

##### Reasoning-Effort Resolution: catalog-first, hardcode fallback

The Copilot provider's outbound contract
(`CopilotOutboundContract.resolve_reasoning` in `providers/copilot.py`) owns the
single reasoning-effort rule for Chat, Responses, and — via the shared
`pick_closest_effort` primitive — the Messages binding. It chooses one of two
paths per request, decided solely by whether `catalog_effort_values` is `None`.

**`catalog_effort_values` comes from the in-memory model cache only**
(`CopilotCatalog.effort_values`); it never blocks the request on a network
fetch. It returns a tier list when the model advertises `reasoning_effort` in
its catalog `capabilities.supports`, and returns `None` in **two** distinct
cases:

1. the catalog cache is cold (the model list has not been fetched yet), or
2. the cache is warm but that model's `supports` block carries no
   `reasoning_effort` field at all.

Both cases fall back to the hardcoded family heuristic — so "the cache is warm"
is *not* sufficient to guarantee the catalog path; the model must also advertise
the field.

**Path A — catalog advertises tiers (`effort_values` returns a list):**
An exact match is preserved; an above-catalog request (e.g. `max` when the
catalog tops out at `high`) uses the highest supported tier at or below it.
Chat and Responses requests below the model's reasoning floor use the lowest
supported tier. `off` and `none` are disabled-reasoning aliases: they send
`none` when it is supported, otherwise use the lowest supported reasoning tier,
or omit reasoning for a model with an explicitly empty effort list. Omitted
effort remains omitted; it is not an implicit request for the floor.

Copilot's `gpt-6.1-sol` catalog has advertised `none` even though its Responses
endpoint rejects it. Router-Maestro corrects this verified model-specific
discrepancy before selecting a tier or publishing model capability metadata;
its cold-cache floor is `low`. Other models retain their own declared tiers.
The native Responses path and translated Chat/Responses payloads use the same
resolution, including `off` or `none` from clients such as DSH.

The generated DSH effort map offers `off: none` only when disabled reasoning
is supported. Mandatory-reasoning models expose only their actual tiers; they
do not label their minimum as `off`. Router-Maestro still accepts disabled
aliases from legacy clients and clamps them independently of the UI catalog.

**Path B — no catalog reasoning info (`effort_values` returns `None`):** the
static family heuristic `_known_reasoning_support(model)` decides support
(`claude-opus-4.{6,7,8}` / `claude-sonnet-4.6` and `gpt-5*`/`o1`/`o3`/`o4` →
supported; `claude-*-4.5` and older, `gpt-4*`, `gemini-2.5` → unsupported →
reject; otherwise unknown). Chat then applies family-specific downgrades
(`claude-*` `xhigh`/`max` → `high`; other models `max` → `xhigh`; unknown-family
`xhigh` → `high`), while Responses applies the generic `downgrade_for_upstream`
(native tiers pass through, `xhigh`/`max` → `high`). This path is the
startup-window and no-advertised-field safety net, not the steady-state path.

**Observed catalog state (live probe, 2026-07-16, 21 Copilot models):** every
reasoning-capable model advertises tiers and therefore uses Path A — for
example `claude-opus-4.6`/`sonnet-4.6` advertise `[low, medium, high, max]`,
`claude-opus-4.7/4.8`/`sonnet-5` add `xhigh`, the `gpt-5.4/5.5` family advertises
`[none, low, medium, high, xhigh]`, and `gpt-5.6-*` adds `max`. Only four models
lack the field and fall to Path B — `claude-haiku-4.5`, `claude-opus-4.5`,
`claude-sonnet-4.5`, and `gemini-2.5-pro` — and all four resolve to
`known=False`, so Path B rejects reasoning for them rather than downgrading.
Concrete downgrade examples: `claude-opus-4.6` (no `xhigh` advertised) maps a
requested `xhigh` down to `high`; `gpt-5-mini` (tops at `high`) maps `max`/`xhigh`
down to `high`; `gpt-5.6-*` (advertises `max`) preserves a requested `max`
unchanged.

Anthropic dispatcher routing first freezes a model-only `GenerationRoutePlan`.
Thinking budget, reasoning support, and representability are then evaluated for
the concrete provider/model/binding attempt. Candidate-specific validation uses
the limits of the model that will receive the request; protocol conversion is
prepared only when that attempt is actually tried.

#### OpenAI / OpenAI-Compatible (`providers/openai_base.py`)
- Direct passthrough of OpenAI format
- Adds `stream_options: {"include_usage": true}` for streaming
- Converts a representable thinking budget to `reasoning_effort`
- Rejects an explicit semantic option it cannot represent instead of dropping it

At the public OpenAI Chat boundary, client `stream_options.include_usage` is a
response-encoding preference rather than a provider capability. With explicit
`true`, Router-Maestro collects upstream usage and emits one final
`choices: []` usage chunk immediately before `[DONE]`; explicit `false`
suppresses usage on the downstream stream. Omitting `stream_options` preserves
the pre-existing Router-Maestro wire shape. `stream_options` on a non-streaming
request, non-boolean `include_usage`, and unsupported nested members receive an
OpenAI-native HTTP 400 before provider selection or I/O.

---

## Option and Error Policy

| Request value | Behavior |
|---|---|---|
| Provider supports the option natively | Forward the typed value |
| Entry and provider use different names/shapes | Translate without changing semantics |
| Requested reasoning tier is unavailable | On `minimal < low < medium < high < xhigh < max`, use the highest supported tier no greater than requested, or reject if none exists |
| Unknown reasoning tier or sub-`low` token budget | Reject; do not guess a tier or increase effort |
| Semantic option cannot be represented | Return the entry protocol's native HTTP 400 error before provider I/O |
| Unknown provider extension | Reject; extensions cannot overwrite core payload fields |

OpenAI errors use `invalid_request_error`, Anthropic errors use an
`invalid_request_error` envelope, and Gemini errors use `INVALID_ARGUMENT`.
Static capability/option failures are non-retryable and never authorize a model
switch. Cross-protocol codecs use an explicit field-coverage registry: an
unmodeled explicit field is rejected with its parameter path rather than being
silently discarded.

The concrete provider policy is intentionally conservative:

| Provider transport | Representative supported translations | Explicit rejection examples |
|---|---|---|
| Copilot Chat | temperature, tools/tool choice, `top_p`, penalties, stop, user, metadata, service tier, downward reasoning-tier selection | `top_k`, Gemini candidate count/response MIME type, conflicting stop fields, unknown extensions |
| Copilot Responses | tools/tool choice, parallel tools, `top_p`, metadata, service tier, downward reasoning-tier selection | any explicit temperature, unsupported tool types, unknown extensions |
| OpenAI/custom Chat Completions | OpenAI-native temperature, tools/tool choice, `top_p`, penalties, stop, user, metadata, service tier; extended reasoning tiers are downgraded to upstream `high` | `top_k`, Gemini candidate count/response MIME type, conflicting stop fields, unknown extensions |
| Anthropic Messages | temperature, tools/tool choice, `top_p`, `top_k`, stop sequences, metadata/user, service tier, thinking and effort | penalties, Gemini candidate count/response MIME type, conflicting stop fields, unknown extensions |

Model operation/feature capabilities are checked during route planning before
this payload policy runs. A fallback candidate is eligible only when its
provider transport and selected model can support the requested operation and
required tools, vision, reasoning, or parallel-tool feature (or support is
explicitly unknown and the runtime contract permits probing). An explicitly
selected model remains primary; configured priorities can follow it only after
a retryable execution failure, even when the primary was absent from the
priority list. Static option/capability errors never trigger fallback.

When a Chat-shaped request is adapted to the Copilot Responses transport, the
Responses policy also rejects `frequency_penalty`, `presence_penalty`, `stop`,
`user`, `top_k`, `stop_sequences`, Gemini candidate count, and Gemini response
MIME type. This applies whether the entry protocol was OpenAI Chat, Anthropic,
or Gemini: the rejection is encoded as that entry protocol's HTTP 400 and is
resolved before provider I/O or model fallback.

Some protocol information still has no lossless counterpart:

| Field | Boundary behavior | Reason |
|---|---|---|
| OpenAI `refusal` → Anthropic | Mapped to text at the final protocol boundary | Anthropic has no equivalent refusal content-block type |
| OpenAI `refusal` → Gemini | Rejected before provider I/O | Gemini has no equivalent refusal part, and text would lose the refusal distinction |
| Assistant `thinking` blocks in Anthropic → legacy OpenAI history | Legacy facade omits visible reasoning; dispatcher capsules preserve compatible Responses continuation and exact-binding Copilot Chat continuation | Standard Chat has no lossless opaque continuation slot; Copilot exposes a provider-private one |
| Images/documents in `tool_result` | Preserved as a follow-up multimodal user message | OpenAI `tool` messages accept text only |
| `tool_reference` blocks | User message translation | Logged and skipped |

OpenAI refusal is otherwise kept distinct end to end: assistant history,
provider payloads, Chat-to-Responses conversion, Responses parsing, non-stream
output, and `response.refusal.delta` streaming events all retain the typed
value.

---

## Model Listing Endpoints

Both API flavors expose model metadata from all registered providers. Every
public `id` is `provider/model-id`, so a listed model can be sent back without
losing provider identity. Bare IDs remain accepted as convenience aliases, but
they do not select a provider.

The public encoder uses explicit catalog provenance. It always retains a raw
upstream namespace, even when that namespace equals the provider name. For
example, provider `openrouter` and raw upstream ID `openrouter/auto` produce
`openrouter/openrouter/auto`. A catalog adapter must explicitly mark a value as
already public before Router-Maestro removes one provider prefix. An unknown
provider prefix is a scoped lookup failure (`404`), not an invitation to fuzzy
match across providers.

| Endpoint | Format | Key Fields |
|---|---|---|
| `GET /api/openai/v1/models` | OpenAI `ModelList` | `id`, `owned_by`, total `context_window`, token/context limits, transport and feature capabilities, reasoning efforts, `virtual` |
| `GET /api/anthropic/v1/models` | Anthropic `ModelList` | `id`, `display_name`, `supports_thinking`, `supports_vision` |

The OpenAI-compatible `context_window` field is the combined input and output
capacity used by DSH and similar model-discovery clients. `max_prompt_tokens`
and `context_window_options[].max_prompt_tokens` remain prompt-only limits when
the provider explicitly publishes them. Router-Maestro does not expose its
internal `total - maximum output` safety calculation as a public context tier;
the Codex config exporter performs that calculation separately for Codex's
prompt-only `context_window` field.

Both call `router.list_models()`, which aggregates and de-duplicates `ModelInfo`
from all providers. Successful OpenAI Chat/Responses, Anthropic, Gemini, and
beta-alias responses likewise report the qualified model that actually served
the request. If execution falls back, the response reports the fallback
candidate rather than the originally requested alias.

Stable generation paths are `/v1/messages` (also
`/api/anthropic/v1/messages`), `/api/openai/v1/chat/completions`, and
`/api/openai/v1/responses`. The former Router-Maestro beta Messages and
Responses URLs are temporary aliases to the same dispatcher, not separate
transport implementations. Version 0.9 is their final compatibility window;
`/api/openai/beta/v1/responses`, `/api/anthropic/beta/v1/messages`, and
`/api/anthropic/beta/v1/messages/count_tokens` are removed in 1.0.0. Gemini
keeps `/api/gemini/v1beta/...`: `v1beta` is the Gemini protocol version and is
unrelated to the RM beta aliases.

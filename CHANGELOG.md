# Changelog

All notable changes to Router-Maestro are documented here.

---

## v0.9.24 (2026-12-23)

### Added

- [Native web search](docs/configuration.md#native-web-search) with a provider
  picker in the CLI and Web portal. Connected providers advertise search and
  optional page retrieval. DeepSeek is the first bundled implementation.
  Antigravity receives cited excerpts from its standalone
  Gemini search request. Codex can search, open pages and find text using its
  standalone Alpha Search endpoint. DeepSeek Harness can search and fetch
  pages under `/api/anthropic/v1/tools` or `/v1/tools`. The standalone backend
  defaults to disabled and can be configured per server.
- Generate [DSH search settings](docs/configuration.md#dsh-search) for all
  profiles from the CLI or Web portal. Choose standalone search or an
  Anthropic Messages search model and configure page retrieval separately.

## v0.9.23 (2026-12-23)

### Fixed

- Antigravity can continue a Gemini conversation after `read_file` returns an
  image. Router-Maestro now accepts [multimodal tool results](docs/api-translation.md#gemini-tool-result-images)
  with `functionResponse.parts` and `mediaResolution` and preserves the image
  and its tool call ID across parallel calls.

## v0.9.22 (2026-12-17)

### Added

- Manage [model aliases](docs/configuration.md#model-aliases) per deployment
  with `router-maestro model alias` or **Model Aliases** in the local portal.
  The eight existing mappings are editable defaults. Alias lookup supports
  fuzzy matches and protects real provider IDs. ([#215](https://github.com/MadSkittles/Router-Maestro/pull/215))

### Fixed

- A Gemini client can switch between Gemini models on Copilot Chat in the
  same conversation, including custom/aliased models that replay Base64
  placeholder signatures. Router-Maestro checks the full history, keeps visible
  messages and tool results, and replays only the selected model's reasoning.
- Antigravity's conversation titles can use the unsuffixed Flash Lite ID
  through the default preview alias.

## v0.9.21 (2026-12-16)

### Fixed

- **Routed models and usage are visible without full audit tracing.** One
  INFO summary per generation request records the final provider/model,
  client hint, reported token counters, outcome, duration and end-to-end
  throughput, including streaming and cancelled requests. See
  [request usage logs](docs/observability.md#request-usage-logs).

## v0.9.20 (2026-12-14)

### Added

- **OpenAI Decisions API for GitHub Copilot and OpenAI.** Send a `POST` to
  `/api/openai/v1/decisions` with `github-copilot/gpt-6-luna-decisions` or
  `openai/gpt-6-luna` to get predicate, choice, or score answers. The model
  prefix selects the provider directly, without priority routing or fallback.
  Decisions requests support the same opt-in audit tracing as other inference
  routes. ([#212](https://github.com/MadSkittles/Router-Maestro/pull/212))

## v0.9.19 (2026-12-02)

### Fixed

- **Gemini streams no longer send SSE comment keepalives.** When a Gemini
  stream was idle for 5 seconds, for example while a model generated a long
  tool call, Router-Maestro sent `: keepalive`. Antigravity's Go SDK failed with
  `iterateResponseStream: invalid stream chunk: : keepalive`, and the Python
  google-genai SDK cannot parse it either. The Gemini route now keeps idle
  streams alive with a blank-line block, which all Gemini SDKs skip.

## v0.9.18 (2026-12-02)

### Fixed

- **Gemini `functionResponse` parts are accepted in `model` contents.**
  Antigravity replays tool results inside `role: "model"` contents, which
  failed with `functionResponse requires user role`. A `functionResponse` is
  now a tool result whatever content role carries it.
- **Antigravity's tool-call safety rater reaches a Copilot model.** Antigravity
  rates each pending tool call with `gemini-3.1-flash-lite-preview`, which
  GitHub Copilot does not serve. The Copilot provider now maps that model ID to
  `gemini-4-neon`, like the existing `codex-auto-review` alias.
- **Copilot Chat service warnings no longer fail cross-protocol streams.**
  While a model is degraded, Copilot adds `copilot_warning_messages` (for
  example `model_degraded_github`) to the first Chat chunk. Gemini, Responses,
  and Messages clients routed to Copilot Chat got `502 Upstream openai_chat
  stream cannot be decoded`. The field is now stripped like other
  Copilot-private metadata, and each warning is logged.
- **Copilot Responses cache-write TTL usage no longer fails cross-protocol
  streams.** Copilot now adds `input_tokens_details.cache_write_tokens_details`
  (per-TTL cache-write counts) to Responses usage. Gemini, Chat, and Messages
  clients routed to a Responses model got `Internal server error` at the end of
  the stream. The breakdown is now stripped with the private
  `cache_write_tokens` count.

## v0.9.17 (2026-12-01)

### Fixed

- **Gemini text parts may carry a thought signature.** Gemini 3 signs a turn
  without function calls on its last part, and Antigravity can move a dropped
  thought part's signature onto answer text. Such model text parts failed with
  `signature requires a thought or functionCall part`; their signature is now
  restored as that turn's reasoning state, like a `functionCall` carrier.

## v0.9.16 (2026-12-01)

### Fixed

- **Gemini `thinkingLevel: XHIGH` is accepted.** google-genai defines an
  `XHIGH` thinking level that Antigravity sends, which v0.9.15 rejected as
  `unsupported level`. Every Router-Maestro effort tier is now accepted as a
  level, so the request reaches the model's matching `xhigh` effort.

## v0.9.15 (2026-12-01)

### Fixed

- **Gemini 3 `thinkingLevel` is accepted.** Clients such as Antigravity send
  `generationConfig.thinkingConfig.thinkingLevel` instead of a token budget,
  which previously failed with `field is not representable`. The level now maps
  to the effort tier of every transport (Chat `reasoning_effort`, Responses
  `reasoning.effort`, Messages `output_config.effort`); combining it with
  `thinkingBudget` is rejected, as in the Gemini API.

## v0.9.14 (2026-12-01)

### Fixed

- **Gemini thought signatures use the JSON bytes format.** Router-Maestro
  reasoning capsules in `thoughtSignature` are now standard Base64-encoded,
  allowing strict Gemini SDKs such as Antigravity CLI to read streaming and
  non-streaming responses. New and legacy unencoded capsules retain the same
  authentication and provider/model/transport affinity checks on replay; native
  Gemini signatures and other API formats remain unchanged. Streaming Gemini
  function calls also retain their opaque signatures while buffering arguments.
- **Gemini tool-call IDs survive Chat round trips.** Gemini `functionCall.id`
  now maps only to the tool invocation ID, rather than also being treated as a
  Responses output-item ID that Chat cannot represent. Streaming conversion
  also keeps parallel Chat calls in separate per-call argument buffers, so
  explicit IDs and out-of-order results remain correctly associated on replay.
  Upstreams that omit or reuse the Chat `index` for each call (such as Ollama
  or legacy provider plugins) start a new buffer per call ID instead of failing
  the stream.
- **gemini-cli tool loops keep their reasoning state.** gemini-cli drops thought
  parts from history and adds `skip_thought_signature_validator` to the first
  unsigned function call. That documented placeholder (and
  `context_engineering_is_the_way_to_go`) now carries no state, so it no longer
  makes Copilot Chat ineligible or fails tool-call encoding. Router-Maestro also
  repeats a reasoning capsule on the first following `functionCall`, and restores
  it from there as that step's reasoning, so Copilot Chat `reasoning_opaque`,
  Responses reasoning items, and Anthropic signed thinking survive clients that
  drop thought parts.
- **google-genai chat sessions keep streamed Gemini turns.** Streams no longer
  emit a candidate-less usage chunk or an empty-parts finishing chunk, which
  made `client.chats`/`ai.chats` silently drop each streamed turn from history.
  Usage now rides on the finishing chunk. Replayed per-chunk model contents are
  rejoined into one turn, including streamed thought text with its signature,
  so Responses reasoning items replay unchanged.
- **Gemini streams and tool loops work on Responses and Messages transports.**
  Answer text after a reasoning item no longer fails as a non-zero candidate,
  `functionResponse` turns no longer carry a redundant message name that
  Responses and Messages cannot represent, and Anthropic thinking blocks from a
  Messages binding can be sealed for Gemini clients with their complete streamed
  thinking text.
- **Capsule detection is limited to real carriers.** Request inspection reads
  only part-level `thoughtSignature` values, so capsules copied into tool
  arguments or results no longer pin routing, and re-encoded Base64 capsules
  without padding or with line breaks are still recognized. Audit traces now
  redact Chat `reasoning_opaque` and `thinking_signature` values.

### Upgrade notes

- Gemini reasoning capsules are now emitted as Base64 and may also appear on
  function calls. v0.9.13 and earlier cannot read these carriers, so upgrade
  every replica behind a load balancer together. After a rollback, Gemini
  conversations started on this version must be restarted.

## v0.9.13 (2026-11-11)

### Fixed

- **Copilot Gemini accepts boolean subschemas and parameterless object tools.**
  GitHub Copilot Gemini rejects a whole request with a bare `400 Bad Request`
  when any tool uses a `true` subschema under `properties`, `items`,
  `prefixItems`, `anyOf`, `oneOf`, or `allOf`, or declares top-level
  `parameters` as an object without `properties` (common for MCP tools that take
  no arguments). The Copilot Chat binding now sends the equivalent `{}` and
  `properties: {}` for `gemini-*` models; other models keep the original schema.

## v0.9.12 (2026-10-27)

### Fixed

- **Codex Auto-review uses GPT-6 Luna through Copilot.** The internal
  `codex-auto-review` alias now maps to the bare upstream model ID `gpt-6-luna`
  instead of the retired `gpt-5.4-mini`. The mapping remains independent of the
  client's selected conversation model and hidden from the public model catalog.

## v0.9.11 (2026-10-15)

### Fixed

- **Copilot disabled reasoning respects the model's supported floor.** OpenAI
  Chat and Responses accept `off` and `none`, preserve genuinely supported
  disabled reasoning, and otherwise select the lowest supported effort. The
  verified GPT-6.1 Sol catalog discrepancy no longer sends unsupported `none`.
- **Copilot streaming HTTP errors retain diagnostic audit bodies.** Opt-in
  audit captures redacted error JSON, including authentication retries, without
  pre-reading successful SSE or exposing raw errors in normal logs.
- **DSH catalogs do not offer misleading Off choices.** Generated effort maps
  offer Off only when the model supports disabled reasoning; legacy requests
  remain compatible through Router-Maestro's provider-side normalization.
- **HTTPS uploads have a five-minute read allowance.** The production Traefik
  Compose template uses a `300s` request-body read timeout instead of the
  default `60s`, with container-recreation instructions in the deployment guide.

## v0.9.10 (2026-09-23)

### Fixed

- **Copilot HTTP client rotation no longer interrupts active streams.** The five-minute
  HTTP/2 client rollover now retires an aged client, sends new requests through a fresh
  client, and waits for requests already using the old client to finish before closing it.

## v0.9.9 (2026-09-23)

### Fixed

- **Claude Code recognizes 1M total windows with reserved output capacity.** CLI, Web Portal,
  and live-client validation now append the `[1m]` hint when a catalog tier exposes a 1M
  combined context as separate prompt and output budgets, including Claude Opus 5.5's
  872K prompt plus 128K output window.

## v0.9.8 (2026-09-10)

### Changed

- **DeepSeek model discovery follows the V4.1 catalog.** `deepseek-flash` is
  advertised as multimodal DeepSeek-V4.1-Flash with its documented 1M total
  context and 384K maximum output. Retired `deepseek-v4-flash` and
  `deepseek-v4-flash-vision-exp` IDs remain accepted as hidden compatibility
  aliases that route to the canonical model.

### Fixed

- **DeepSeek context overflow is exposed as a safe structured signal.** Exact,
  bounded upstream context-limit errors become `context_length_exceeded` with
  `X-Router-Maestro-Error-Signal: context_window_exceeded`, allowing DSH Web to
  compact and retry instead of treating the response as an ordinary 400. The
  upstream token counts and request contents remain private.

## v0.9.7 (2026-09-10)

### Added

- Explicit provider plugin registration shared by application startup, Router
  generations, authentication discovery, and provider-owned HTTP endpoints.
  DeepSeek Files now uses this extension contract, retaining existing paths and
  adding `/api/providers/deepseek/v1/files` aliases.
- Native Responses bindings for the built-in OpenAI provider; custom
  OpenAI-compatible services opt in with `options.responses: true`.

### Changed

- Centralized default transport chains and separated capability fallback from
  provider error recovery. Copilot retains explicit compatibility and recovery;
  Gemini ingress now prefers Chat. DeepSeek permits capability-based fallback
  without replaying failed native attempts. Model fallback remains independent.
- Provider-declared codec options replace Copilot name checks in the runtime
  factory. Standard Anthropic token counting now calls a provider capability,
  and binding-only providers no longer need legacy Chat implementations.

### Fixed

- Plugin endpoints select error formats per HTTP method, reject route/provider
  collisions, and hold the current Router generation until response completion.
- Plugin route collision checks and CORS metrics resolve nested, prefix-aware
  routes on both eager and lazy FastAPI router versions.
- A failure while setting up request context now releases its already-acquired
  Router lease instead of preventing generation shutdown.

## v0.9.6 (2026-09-09)

### Fixed

- **DSH model discovery now receives combined context capacity.** The
  OpenAI-compatible model catalog publishes `context_window` as the total input
  plus output window and no longer exposes Router-Maestro's derived
  `total - maximum output` safety budget as a provider context tier. DeepSeek
  therefore remains 1M in DSH, while the Codex catalog continues to use 616K
  for `context_window` and 1M for `max_context_window`.

## v0.9.5 (2026-09-09)

### Added

- **DeepSeek is available as a built-in multi-protocol provider.** Authenticate
  with `router-maestro auth login deepseek`; the live V4 catalog exposes
  `deepseek-v4-flash`, `deepseek-v4-pro`, and
  `deepseek-v4-flash-vision-exp` with documented context, reasoning, tools,
  and vision metadata.
- **DeepSeek's OpenAI and Anthropic APIs stay native end to end.** OpenAI Chat,
  OpenAI Responses, and Anthropic Messages requests use matching raw identity
  bindings, while Gemini requests alone convert to DeepSeek Chat. DSH can point
  its `deepseek-official` custom Base URL at `/api/openai/v1` and retain its
  native bare model IDs and extensions.
- **DeepSeek vision files work through the same DSH Base URL.** The OpenAI-style
  `/api/openai/v1/files` upload, list, retrieve, and delete routes proxy directly
  to DeepSeek with the server-side credential, preserving multipart uploads and
  provider error responses for DSH's reuse and quota-recovery behavior.
- **DeepSeek reasoning and usage extensions survive protocol boundaries.** The
  Responses surface accepts `reasoning.effort: none`, Anthropic token counting
  uses DeepSeek's native endpoint, and Chat conversion normalizes DeepSeek's
  cache-hit/cache-miss counters without weakening strict usage validation.

## v0.9.4 (2026-09-07)

### Added

- **DeepSeek Harness configuration is available in the CLI and Web Portal.**
  `router-maestro config dsh` and the local portal generate the
  `llm-pi-ai.providers.router-maestro` catalog plus `agent-default-model` in
  `~/.dsh/settings.yaml`. Existing unrelated settings and comments are preserved,
  model IDs remain provider-qualified, and DSH project scope is rejected because
  Harness does not load a project-level settings file.

### Fixed

- **Generated client catalogs use each client's real context-window semantics.**
  Codex catalog `context_window` now carries the largest upstream prompt budget while
  `max_context_window` carries the combined prompt + output window; stale user-level
  global context and compact overrides are removed so they cannot mask those per-model
  values. DSH `contextWindow` uses the combined total and does not set a request
  `maxTokens` default.

## v0.9.3 (2026-09-06)

### Fixed

- **Router-Maestro GPT labels stay distinct in Codex.** Generated model catalogs replace
  the leading `GPT-` in Router-Maestro display names with `GPT `, for example
  `GPT-5.6 Sol` becomes `GPT 5.6 Sol`, so Codex retains the GPT prefix instead of applying
  its bundled-model label formatting. Generated descriptions use the same label; bundled
  models, model IDs, provider source metadata, and remaining hyphens stay unchanged.

## v0.9.2 (2026-09-05)

### Fixed

- **Generated Codex model catalogs preserve client-only Ultra modes.** GPT-6 Astra, GPT-5.6
  Sol, GPT-5.6 Sol Fast, GPT-5.6 Terra, and Router-Maestro Auto now advertise Codex Ultra
  with Multi-Agent V2 metadata while mapping the actual upstream reasoning request to each
  model's supported `xhigh` or `max` effort. Other models remain limited to their provider
  catalog capabilities.
- **Internal model labels stay out of Codex display names.** The generated
  `router-maestro-models.json` removes a trailing `(Internal only)` marker from display names
  and descriptions without changing model IDs or the provider's source metadata.

## v0.9.1 (2026-08-29)

### Fixed

- **Auto Routing Profile focus rings are no longer clipped.** Once the reveal animation settles,
  the Portal restores visible overflow around the Auto panel and its grid content so the yellow
  focus outline renders completely for Mode, Router Model, and task-model selectors. Reveal and
  collapse transitions still clip their animated content.

## v0.9.0 (2026-08-29)

### Added

- **Smart Auto routing and strict priority profiles.** The virtual `router-maestro` model now
  supports a default task-router profile with a bounded router-model classifier and explicit
  `fast`, `general`, `coding`, and `deep_reasoning` mappings, plus a strict priority-chain mode
  that can never fall back to provider catalog order. CLI and the local Web Portal can configure
  both profiles, while existing non-empty priority configurations migrate without changing their
  effective order.
- **Server-owned Auto model metadata.** OpenAI, Anthropic, and admin model catalogs now expose one
  virtual Auto entry whose context limits and capabilities are aggregated from the configured
  execution models. Codex catalog generation consumes that entry instead of synthesizing metadata
  from an unrelated baseline model.

### Changed

- **0.9 is the final minor line before 1.0.** The Router-Maestro beta route aliases remain
  available for this release as a last migration window. They are deprecated and will be removed
  in 1.0.0: use `/api/openai/v1/responses`, `/api/anthropic/v1/messages`, and
  `/api/anthropic/v1/messages/count_tokens` now. Gemini's `/api/gemini/v1beta` path names the
  Gemini protocol version and is not part of this removal.
- **Documentation is organized around product value and task-oriented guides.** The README now
  leads with cross-client Copilot catalog access, protocol-independent routing, Auto, and the
  shortest local setup. Detailed client/provider configuration and deployment/upgrade/rollback
  procedures live in dedicated guides with copy-ready AI-agent prompts, while the new contributor
  guide documents architecture boundaries, offline/live validation, and safe revision-aware audit
  tracing.
- **Auto capability filtering is request-aware.** Smart Auto filters explicit tool, vision,
  reasoning, parallel-tool, file, structured-output, and output-limit requirements before asking
  the router model. It uses the actual request's estimated input size and a 70% prompt-window
  safety threshold; if no model is below the threshold, all hard-compatible models tied for the
  largest window remain eligible. Claude Code's `[1m]` suffix remains a client-side auto-compact
  hint and does not force server routing. If only one execution model remains, classification is
  skipped and the original request retains its identity fast path.
- **Auto context-overflow recovery is bounded.** Copilot's exact
  `model_max_prompt_tokens_exceeded` response can move a Smart Auto request to a larger configured
  task model, or another model tied for the largest context, before the first response frame.
  Ordinary 400, 429, and 5xx failures do not trigger this context-only fallback.

### Fixed

- **The Web Portal keeps user target paths stable and reveals Auto configuration smoothly.**
  Preview and Apply no longer replace friendly paths such as `~/.claude/settings.json` with a
  momentary absolute home path, and selecting Router-Maestro Auto now expands its routing profile
  with a slower reduced-motion-aware transition, brighter border/scan flare, and a matching
  collapse animation when leaving Auto. Claude Code's long-context choice is labeled `1M
  extended` while retaining the same underlying `[1m]` client hint.

## v0.8.2 (2026-08-28)

### Added

- **Codex configuration can refresh its model catalog on every run.** CLI and web configuration
  now offer a default-on choice to rebuild `~/.codex/router-maestro-models.json` from the selected
  live Router-Maestro context. User- and project-level configurations both support the refresh;
  project configs point to the shared user catalog, web Apply bypasses the portal model cache, and
  Preview remains side-effect free.

### Fixed

- **Codex App can use bare models with code-mode tool history.** Shallow OpenAI request
  inspection now treats only string-valued `type` fields as content-block discriminators, so
  nested object and array `type` values in Codex Desktop `additional_tools` JSON Schemas no
  longer raise an internal error before provider I/O. Chat and Responses share the same guarded
  scanner, while real image and file blocks remain detectable.

- **Live Claude validation preserves the server-default 1M context.** The reusable model runner
  and TUI runbook now retain Claude Code's `[1m]` hint when the selected catalog model defaults to
  the 1M tier, preventing qualified custom IDs from falling back to an early compact window during
  file/MCP multi-turn checks.

## v0.8.1 (2026-08-28)

### Added

- **Repeatable deployed Claude/Codex validation.** The live-validation Skill now includes a
  context-aware runner that fetches the current server model list, executes one-shot smoke and
  two-request recall cases through both clients, generates isolated version-matched Codex model
  metadata, retries only explicit transient 5xx failures, and emits optional sanitized JSON/TSV
  diagnostics without changing persistent client configuration.

### Fixed

- **Codex can resume summary-only reasoning on Chat-only models.** Responses
  reasoning items without non-empty encrypted continuation state are now
  projected as ordinary Chat reasoning history instead of being misclassified
  as opaque state and rejected before provider I/O. Non-empty encrypted state
  remains affinity-bound and fails closed on incompatible transports.

- **Claude Code no longer needs hidden recovery retries on Chat-only models.**
  Message-level system context is accepted at the Anthropic ingress, empty
  thinking signatures are treated as absent continuation state, and ordered
  reasoning fragments surrounding one valid provider capsule are merged for
  Chat replay. Multiple opaque states still fail closed.

---

## v0.8.0 (2026-08-28)

### Added

- **Loopback-only local configuration portal.** `router-maestro web` opens a
  BIOS-style local UI that switches deployment contexts, measures `/health`
  RTT, loads the selected context's authenticated model catalog, copies the
  context API key without displaying it, and previews or writes Claude Code,
  Codex, and Gemini configuration with automatic backups. Project targets are
  merged from the clients' user-level trust stores and an owner-only explicit
  Router-Maestro project registry.

- **Protocol-neutral lazy generation dispatcher.** Anthropic Messages, OpenAI
  Chat, OpenAI Responses, and Gemini generation entry points now resolve the
  provider/model independently from the upstream Messages, Chat, or Responses
  binding. Copilot can expose all three bindings, including the key Claude Code
  scenario where an Anthropic request uses a Responses-only GPT model. The
  offline contract matrix covers all 4×3 flows in streaming and non-streaming
  modes. Gemini token counting remains a separate native-count/estimator
  operation, and this release does not add a Gemini-native provider.

- **Authenticated reasoning continuation capsules.** Provider-owned opaque
  Responses state can cross Anthropic or Gemini boundaries in an AES-256-GCM
  `rmr1` capsule and return to its original provider/model/binding. A shared
  environment key supports multi-instance deployments and decrypt-only previous
  keys support rotation; single-instance installs atomically create an
  owner-only XDG key file. Invalid keys, tampering, and affinity mismatches fail
  closed before provider I/O.

- **Generation-attempt observability.** Prometheus now exports the bounded
  `router_maestro_generation_attempts_total` labels `entry_protocol`,
  `upstream_transport`, `conversion_mode`, `outcome`, and `ir_materialized`.
  Exact provider/model/binding identities are recorded only in opt-in audit
  attempt artifacts to avoid high-cardinality metric labels.

### Fixes

- **Copilot Responses usage survives intermittent zero public counters.** Under
  sustained traffic, Copilot can return a valid response with an all-zero
  standard usage snapshot while its private billing token details still contain
  the actual counts. Router-Maestro now repairs only missing or zero standard
  fields before stripping the private metadata. Existing positive values remain
  authoritative, and malformed public usage still fails closed.

### Changed

- **Claude Code and Codex can use non-OpenAI Copilot models through their
  native client protocols.** Responses-to-Chat conversion now explicitly
  accepts Codex client metadata, cache hints, reasoning-summary preferences,
  and namespace tool registries. Namespace functions are projected through a
  reversible Chat-safe name, while Copilot Grok Responses requests flatten the
  same registries around an upstream limitation and restore namespaces on the
  returned tool calls. Copilot Chat `reasoning_opaque` state is sealed into an
  RM capsule for Anthropic replay, allowing multi-turn Claude Code tool flows
  on Chat-only Gemini models without exposing provider-private state.

- **Claude Code configuration now uses live searchable model choices.** The
  wizard no longer injects hard-coded Opus/Sonnet `[1m]` catalog variants or
  writes `ANTHROPIC_SMALL_FAST_MODEL`. Model and context are selected together;
  choosing 1M appends the client-side `[1m]` hint after model ID
  resolution. When no Claude-family model exists, user- and project-level
  configuration map Fable, Opus, Sonnet, Haiku, and subagent roles in strength
  order. The final interactive step asks whether to retain the `provider/`
  prefix; removing it writes bare upstream model IDs without changing their
  spelling.

- **Model lists expose selectable context windows.** Copilot default and
  long-context billing tiers are normalized into `context_window_options` on
  Admin, OpenAI, and Anthropic model-list responses. CLI model tables and
  searchable selectors show every advertised size, and Claude Code only offers
  the 1M hint when the selected model advertises a matching long context. The
  Copilot client identity now tracks the current catalog API, and an existing
  token minted by an older client is refreshed once when CAPI returns its
  billing-metadata upgrade warning.

- **Anthropic tool failures retain their error semantics across OpenAI
  transports.** When an Anthropic `tool_result` with `is_error: true` crosses to
  OpenAI Responses or Chat, Router-Maestro now projects the flag and ordinary
  tool output into a versioned JSON content envelope instead of rejecting the
  request or losing the distinction. The Responses and Chat decoders restore
  the original semantic tool result on replay, including its position in mixed
  tool/text history. Literal non-error output that resembles the envelope is
  escaped so it remains literal, and an unknown projection version fails closed
  rather than being silently misinterpreted.

- **Claude Code no-op context editing can use Responses-only models.** Anthropic
  requests that explicitly preserve all thinking turns with
  `clear_thinking_20251015` and `keep: "all"` now cross to Chat or Responses
  without a local representability error. Standard ephemeral `cache_control`
  hints are explicitly consumed as target-owned cache advice on cross-protocol
  paths, while native Messages still forwards them unchanged. Active context
  edits and additional cache-policy fields remain representability errors
  instead of being silently dropped.

- **Identity traffic avoids semantic IR.** Same-protocol requests and streams
  use a copy-on-write identity path; cross-protocol attempts materialize one
  immutable semantic request lazily and share it across eligible attempts. The
  model route plan now controls model fallback only. A provider exhausts the
  current model's transports before a model switch, and first stream frame
  commitment prevents replay.

- **Stable endpoints own generation behavior.** Stable Anthropic Messages and
  OpenAI Responses paths use the shared dispatcher. Their former
  Router-Maestro beta URLs are temporary aliases for one compatibility cycle,
  and new CLI configuration writes stable URLs. Gemini `/v1beta` remains
  unchanged because that segment is the Gemini protocol version, not an RM
  beta endpoint.

---

## v0.7.10 (2026-08-10)

### Fixes

- **Copilot Responses namespace tools no longer fail when their description is
  blank.** GitHub Copilot rejects namespace tools whose `description` is
  missing, `null`, empty, or whitespace-only. Router-Maestro now normalizes
  those values to the namespace name immediately before the outbound request,
  while preserving non-empty namespace and function descriptions. The same
  contract applies to both `/api/openai/v1/responses` and
  `/api/openai/beta/v1/responses`, without mutating the caller's request body.

- **Copilot GPT-5 Chat rejects unsupported stop sequences locally.** The live
  backend rejects `stop` on GPT-5 Chat models such as `gpt-5.4` and
  `gpt-5-mini`. Router-Maestro now returns a protocol-native `400` before the
  upstream transport or SSE response commits, retaining the client-facing
  parameter name: OpenAI reports `stop`, while Anthropic standard and beta
  routes report `stop_sequences`. Other model families and providers continue
  to forward stop sequences normally.

### Tests

- **Passthrough tests now prove requests positively reached routing.** Replaced
  permissive `status != 400` assertions—which could pass on an unrouted `404`—
  with routing sentinels or real count-token results across OpenAI, Anthropic,
  Gemini, and beta surfaces.

- **Live compatibility coverage follows the catalog transport contract.** Chat
  and tool fixtures now select only models advertising `/chat/completions`, so
  Responses-only models such as `gpt-5.4-mini` and `gpt-5.6-luna` cannot be used
  for Chat probes. Regression coverage exercises the GPT-5 rejection on OpenAI
  and Anthropic standard/beta routes in both streaming modes, and verifies the
  namespace-description fix on both Responses paths.

---

## v0.7.9 (2026-08-04)

### Fixes

- **`output_config` siblings are no longer rejected on the beta Anthropic
  route.** `_validate_beta_request_options` allowed only `effort` and returned a
  `400` naming anything else "not supported by the native Anthropic transport" —
  a claim that is false. Verified live against GitHub Copilot's native
  `/v1/messages`: `output_config.format` (structured outputs) returns `200` with
  schema-conforming output on both streaming and non-streaming, coexists with
  `effort`, and injecting the schema moves `input_tokens` 15 → 179, proving it is
  applied rather than ignored. The rejection broke Claude Code's prompt-hook
  evaluator, which sends `output_config.format` and surfaced the failure as
  `Stop hook error: Hook evaluator API error: API Error: 400`. Router-Maestro now
  validates only `effort` — the one key it consumes — and forwards unrecognized
  siblings for GHC to adjudicate, which it does with a more precise message than
  a local allowlist can produce.

- **A structured-output schema is no longer silently dropped.**
  `sanitize_output_config` rewrote the body to `{"effort": effort}`, and
  `apply_native_anthropic_thinking` popped the whole object twice more (once when
  resolving effort, once for models without a reasoning surface). Fixing only the
  validation would have turned a loud `400` into a silent no-op. Effort is now
  updated in place, an unusable effort is dropped without taking its siblings
  with it, and `output_config` is removed only when nothing remains to send.
  Non-reasoning models keep the schema: `claude-haiku-4.5` rejects
  `output_config.effort` but honors `format` (verified: `200`, `input_tokens`
  158–180 against a ~18 baseline), so only the effort is stripped.

- **`output_config.format` now reaches upstream on the standard route too.** The
  translated path kept only `effort`, so callers on `/api/anthropic/v1/messages`
  received prose where they asked for JSON — a quieter form of the same bug. The
  schema is carried on a typed `ChatRequest.output_format` field (the same
  discipline as the Gemini-only options) so no adapter can discard it unnoticed,
  and is encoded as Anthropic `output_config.format` or OpenAI `response_format`
  per wire. Forwarding on the OpenAI-shaped path is best-effort by design: GHC
  accepts it for Claude and Gemini models alike, and rejecting instead would fail
  requests that succeed today.

- **`output_config.task_budget` is stripped instead of forwarded into a `400`.**
  GHC refuses it on every Claude model tested (`claude-opus-4.6`,
  `claude-sonnet-4.6`, `claude-haiku-4.5`) with `Extra inputs are not permitted`,
  and Claude Code already carries the option behind the
  `task-budgets-2026-03-13` beta, so it can arrive unprompted. This applies the
  existing `store` rule one level down: an option the upstream is known to reject
  is dropped so the request still succeeds. Siblings that are merely
  unrecognized are still forwarded.

- **Native upstream errors are re-encoded into the Anthropic envelope.** The beta
  route forwarded upstream error bodies verbatim on the assumption they were
  "already Anthropic format". They are not: GHC returns at least three shapes on
  this endpoint — a bare `{"message": …}`, an `{"error": {"message": …}}` with no
  `type`, and occasionally a proper envelope — and the shape varies by both error
  kind and model. Clients that switch on `error.type` saw a malformed body. The
  upstream message and status are now preserved inside the canonical envelope; a
  well-formed upstream envelope still passes through unchanged.

### Tests

- **The tolerance convention is enforced by tests, not commit messages.** v0.6.0's
  blanket option-rejection was removed in a previous release, but the rule lived
  only in prose, so a nested carve-out inside `output_config` reintroduced the
  same class of bug. The cross-route passthrough test now covers nested options
  on both Anthropic surfaces alongside the existing top-level cases, and was
  confirmed to fail against the pre-fix code. Registering the beta router in that
  file's fixture also closed a gap where beta assertions had been hitting `404`
  and passing vacuously.

---

## v0.7.8 (2026-07-31)

### Fixes

- **Zero-argument tool calls no longer abort the Anthropic stream.** A tool with
  an empty argument schema made upstream emit only `id` + `name` and never a
  `function.arguments` fragment, so the terminal validation in the Anthropic
  stream reducer ran `json.loads("")` and killed the whole stream with a `502`
  `upstream_protocol_error`. An empty or whitespace-only argument buffer is now
  normalized to `"{}"` at both consumption points — before terminal validation
  and when building the `input_json_delta` payload — so the client receives a
  well-formed `tool_use` block with `input: {}`. The non-streaming path already
  tolerated this, so the two paths previously disagreed on identical upstream
  data; `_parse_tool_call` now normalizes the same way.

### Tests

- **Wire-format regression guard at the Anthropic boundary.** The v0.7.8 fix
  shipped with unit tests that re-parsed `partial_json` before asserting, so
  they verified "the value parses to `{}`" rather than "the SSE stream carried
  the string `"{}"`". Added a parametrized boundary test that drives
  `/api/anthropic/v1/messages` against the scripted upstream and asserts the
  literal `partial_json` bytes, no `error` event, and exactly one
  `message_stop` — over all three shapes upstream sends (no `arguments` field,
  `""`, `"   "`).

## v0.7.7 (2026-07-23)

### Features

- **Bidirectional Gemini reasoning passthrough.** Parse
  `generationConfig.thinkingConfig` (`thinkingBudget`: `>0` enabled / `0`
  disabled / `-1` adaptive; `includeThoughts`) into the internal `ChatRequest`
  so reasoning flows through `resolve_reasoning` and routing treats the request
  as reasoning-capable. On the response side, emit Gemini thought parts
  (`{text, thought: true}`) for both non-stream and stream when
  `includeThoughts` is set. Non-reasoning Gemini models still strip cleanly.

### Fixes

- **Copilot refresh outages no longer turn valid models into persistent 404s.** Reuse a
  persisted Copilot access token while it remains valid, allow a still-unexpired token to
  survive exhausted proactive-refresh retries, and propagate cold-start catalog failures
  instead of misclassifying the requested model as missing.
- **Consistent `reasoning.effort` validation on the Responses beta native path.**
  The beta native `/responses` path lacked the standard path's strict effort
  `Literal` gate, so an invalid effort was silently clamp-and-forwarded (`200`
  where the standard path `400`s) and, in the cold-catalog + known-reasoning
  window, forwarded verbatim upstream. Validate `reasoning.effort` via
  `ResponsesReasoningConfig` before native dispatch so both entry points return
  an identical native `400` with `parameter=reasoning_effort`.

## v0.7.6 (2026-07-23)

### Fixes

- **Resilient Copilot token refresh.** `ensure_token` now checks the valid
  in-memory token before reading `auth.json`, so a transient credential-read
  hiccup no longer turns a good cached token into a spurious `Not authenticated`
  error. The token mint gained a bounded, kind-based retry (3 retries, `0.3·2ⁿ`
  backoff + jitter) for genuinely transient failures (`RATE_LIMIT` /
  `UPSTREAM_STATUS` / `TRANSPORT`); `AUTHENTICATION` (401/403) is never retried.
  Retry now lives in a single layer — the inner retry in `get_copilot_token`
  was removed to avoid multiplicative attempts.
- **Catalog thinking capability for reasoning models.** GitHub Copilot's catalog
  reports `supports.thinking=false` for reasoning-capable models (e.g.
  `claude-sonnet-4.6`, `claude-opus-4.6/4.7/4.8`, `claude-sonnet-5`, `gpt-5.x`,
  `gemini-3.x`) that nonetheless expose `reasoning_effort` tiers. The native
  Anthropic beta passthrough trusted that flag and stripped a valid `thinking`
  request, so these models returned reasoning as plain text with no thinking
  block. `supports_thinking` now follows the same `thinking OR reasoning_effort`
  rule the `REASONING` feature already uses.

## v0.7.5 (2026-07-21)

### Fixes

- **Vision detection tolerates non-string JSON Schema tool types.** Guard the
  image-block membership test in `_contains_image` with an `isinstance(str)`
  check so a tool's JSON Schema `type` field expressed as a list (e.g.
  `["string", "null"]`) no longer raises `TypeError: unhashable type: 'list'`
  while walking the request for image content. Capability/vision detection now
  returns cleanly instead of crashing on such payloads.

## v0.7.4 (2026-07-21)

### Fixes

- **Responses tool compatibility.** Preserve the inner `tools` arrays in Codex
  namespace/MCP wrappers through schema parsing, so populated registries no longer
  look empty and fail validation. Copilot-unsupported Responses tools
  (`web_search`, `web_search_preview`, `code_interpreter`) are now silently
  dropped instead of rejecting the entire request, allowing clients that inject
  them by default to continue.
- **Native Anthropic beta stream keepalives.** Prime planned Copilot streams
  inside the SSE keepalive wrapper and emit an eager ping plus recurring pings
  during long first-frame waits. Claude Code no longer hits its 300-second idle
  timeout on large-context `[1m]` requests; failures after the stream commits
  surface as sanitized SSE error events.
- **Scoped thinking-budget downgrades.** Allow the caller-scoped primary candidate
  to proceed when per-candidate budget adaptation disables thinking because
  `max_tokens` leaves no budget headroom. This prevents a spurious HTTP 400 on
  reasoning-capable models while retaining reasoning-drift guards for fallbacks
  and unscoped requests.

## v0.7.3 (2026-07-17)

### Features

- **Native OpenAI Responses beta passthrough.** New `POST /api/openai/beta/v1/responses`
  forwards Responses-format requests straight to GitHub Copilot's native
  `/responses` endpoint (a raw `response → response` passthrough), mirroring the
  existing `/api/anthropic/beta/v1/messages` route. It is capability-gated — the
  model must resolve to `github-copilot` and advertise the `/responses` endpoint —
  with no env flag. Fidelity fields the translated route re-derives and drops
  (`include`, `previous_response_id`, `prompt_cache_key`, `reasoning.context`)
  survive verbatim to upstream; `store` is stripped because GHC rejects it.
  Non-eligible models fall back transparently to the translated handler. Codex
  config gained a beta-endpoint toggle.
- **Config prompts track the live catalog.** The admin `/models` response now
  exposes `operation_capabilities`, so the client-config beta-endpoint prompts
  (Codex → `responses`, Claude Code → `native_anthropic`) recognize newly-added
  GHC models in real time instead of relying on a hardcoded name list, falling
  back to the model-name heuristic only when the field is absent.

### Changes

- **Removed the experimental Chat→Responses bridge.** The
  `ROUTER_MAESTRO_EXPERIMENTAL_RESPONSES_API` flag and all the Chat↔Responses
  translation + routing-bridge machinery are deleted now that GHC serves
  `/responses` natively and Router-Maestro has a first-class native Responses
  path. An Anthropic/Gemini/Chat request for a GPT-5 model now takes the plain
  translated `/chat/completions` path; responses-only models are reachable only
  via the native `/responses` routes. The responses-eligibility helper is
  retained (relocated to the Copilot catalog) as the cold-start fallback.

## v0.7.2 (2026-07-16)

### Features

- **Optional official model id in generated client configs.** `router-maestro
  config` (claude-code / codex / gemini) can now write a model's official vendor
  id — `gpt-4.1`, `claude-opus-4-6`, `gemini-2.5-pro` — instead of the internal
  `provider/model` form, so the client/TUI recognizes it natively. Opt in with
  the new `--id-style official` flag or the interactive prompt; the default
  stays `qualified` (`provider/model`), which remains unambiguous when several
  providers serve the same upstream id. The option is offered only for models of
  the client's native vendor (Codex↔OpenAI, Claude Code↔Anthropic, Gemini↔Google),
  and the conversion is derived from each vendor's naming convention rather than
  a hardcoded per-model table (Anthropic uses dashes, OpenAI/Google keep dots).

### Changes

- **Per-client config-generation abstraction.** The `router-maestro config`
  command internals are refactored so each supported client owns its entire
  generation flow behind a `ClientConfig` abstraction. Adding a new client is now
  a single focused module plus one registry entry. Behavior-preserving: the
  generated config files are byte-identical to v0.7.1.

## v0.7.1 (2026-07-15)

### Changes

- **Provider-bound option policy (round 2).** GitHub Copilot's outbound value
  policy — reasoning-effort orchestration (previously duplicated across the chat
  and responses paths), tool filtering, and the operation-specific `temperature`
  verdict — is consolidated into a single `CopilotOutboundContract`. One provider
  now has one contract object as the sole authority for what its upstream
  accepts. OpenAI and Anthropic providers keep their own distinct rules. This is
  a behavior-preserving refactor: the full live integration matrix passes with no
  changes to outbound wire payloads.

## v0.7.0 (2026-07-15)

### Changes

- **Provider-bound option policy (round 1).** Inference request schemas are now
  uniformly permissive: options a client sends but Router-Maestro does not model
  are ignored rather than rejected with an HTTP 400/422. A CI guard prevents any
  inference request schema from reintroducing strict `extra="forbid"` rejection.
  The GitHub Copilot native-Anthropic passthrough allowlist moves out of the
  route into a provider-bound `OutboundContract`, so a provider owns the
  knowledge of what its upstream accepts.

### Fixes

- **Unknown thinking siblings on the chat endpoint.** `thinking.display` (and
  any future sibling) sent to `/api/openai/v1/chat/completions` is tolerated and
  dropped rather than rejected; `thinking.type` and `budget_tokens` are still
  validated.
- **Anthropic built-in/server tools.** Tools in the documented built-in shape
  (`web_search_20250305`, `bash_*`, `text_editor_*`, `computer_*`) that carry no
  `input_schema` are accepted instead of returning HTTP 422.
- **Replayed and unmodeled Anthropic content blocks.** `redacted_thinking`,
  `server_tool_use`, and unknown content blocks replayed in message history pass
  through instead of returning HTTP 422.

## v0.6.2 (2026-07-15)

### Fixes

- **Tolerate unknown reasoning siblings on Responses requests.** Codex sends
  `reasoning.context` on gpt-5.6, which was rejected as
  `Invalid request option 'reasoning.context'` (HTTP 400) by a strict reasoning
  sub-schema. Router-Maestro only consumes `reasoning.effort`; unknown siblings
  (`context`, `summary`, future extensions) are now ignored and dropped before
  the upstream request instead of being rejected. The `effort` value is still
  validated, so an invalid tier is still reported.

## v0.6.1 (2026-07-15)

### Fixes

- **Transparent passthrough of unmodeled client request options.** The v0.6.0
  request-option policy rejected any option Router-Maestro does not model as a
  typed field with an HTTP 400, breaking clients that send such options by
  default — Claude Code's `context_management` and Codex's `store`. Options are
  no longer blanket-rejected: verified against the live upstream, GitHub
  Copilot accepts and applies `context_management` (now forwarded to the native
  Anthropic transport), while `store` is dropped before the Responses upstream
  that rejects it. Value-level validation (reasoning effort, temperature/top_p
  conflicts, `include_usage` type) and provider-capability rejections are
  retained.

## v0.6.0 (2026-07-15)

### Changes

- **Capability-aware route planning and stable model identity.** Resolve each
  request once into an immutable provider/model plan, filter or rank candidates
  using provider operations plus per-model capabilities, and consume that same
  plan for validation and execution. Public model-list IDs and response model
  fields are now provider-qualified using explicit raw/public catalog
  provenance; namespaced raw upstream IDs retain their complete suffix. Bare
  aliases remain accepted but do not lock a provider, while unknown provider
  prefixes no longer escape their scope through cross-provider fuzzy matching.
- **Explicit request-option policy.** Cross-protocol options are now typed and
  are preserved, translated, substituted downward when allowed, or rejected
  with the entry protocol's native HTTP 400 envelope. Reasoning effort is never
  silently increased when the requested tier is unavailable. OpenAI Chat
  `stream_options.include_usage` now controls the downstream wire shape:
  explicit `true` emits one final `choices: []` usage chunk before `[DONE]`,
  explicit `false` suppresses usage, and omission preserves the legacy shape.
  Explicit Gemini `generationConfig.stopSequences: []` also retains its
  presence through translation and provider payload construction rather than
  being collapsed into omission.
- **Anthropic beta transport adaptation.** Native Anthropic transport support
  is distinct from model capability. An explicitly selected model without the
  native transport is served through the standard translated path for that
  same model; this is not model fallback.
- **Authoritative request lifecycle and audit documentation.** Document the
  pre-commit non-2xx versus post-commit in-stream error boundary, native
  Responses `incomplete`/`failed`/`cancelled` HTTP semantics, and the shared
  request context that owns configuration, Router leases, audit, and cleanup
  through final ASGI body delivery. Audit traces now retain numbered upstream
  request and response observations instead of assuming one fixed four-file
  bundle; the two observation streams are numbered independently. The
  documented authentication contract
  remains the current one: `ROUTER_MAESTRO_API_KEY` protects both inference and
  administration routes.

### Fixes

- **Consistent application-owned model catalogs.** OpenAI, Anthropic, and Admin
  model-list endpoints now acquire the active application-owned Router
  generation under a lease. Catalogs immediately observe generation rebuilds,
  while an in-flight listing safely retains its old provider resources until
  completion instead of consulting a stale module singleton.
- **Backward-compatible custom-provider options.** Preserve unknown legacy
  `providers.json` option keys across load/save without activating them at
  runtime. Provider definitions are validated independently, so one invalid,
  reserved, or case-insensitive duplicate entry is skipped with secret-safe
  diagnostics instead of hiding every healthy custom provider.
- **Consistent fallback and provider failure semantics.** Normalize transport,
  authentication, rate-limit, upstream-status, upstream-protocol, unsupported,
  and client-request failures into one typed contract and record every planned
  attempt. Stream and non-stream execution now share retry decisions: failures
  before the first provider chunk may advance to the next planned candidate,
  while failures after commitment never switch or replay providers.
- **Copilot runtime operation compatibility.** Classify Copilot's exact,
  structured `unsupported_api_for_model` HTTP 400 as a typed unsupported
  operation across Chat and Responses, stream and non-stream. This lets only an
  automatic candidate whose support was unknown advance within its frozen plan;
  explicit or catalog-supported selections still fail without substitution.
- **Actual response model identity.** OpenAI Chat/Responses, Anthropic, Gemini,
  and beta-native responses now report the provider-qualified model that
  actually executed the request, including after fallback. Provider/catalog
  provenance distinguishes an already-public ID from a raw upstream ID that
  legitimately contains `/`.
- **Provider-scoped Claude Code 1M selections.** Synthetic `[1m]` entries are
  offered only when the exact Copilot catalog source advertises at least a 1M
  context window. The wizard keeps Claude Code's native display key while
  writing a provider-qualified model selection, preventing a duplicate bare
  alias from silently routing the request through another provider.
- **Candidate-bound Anthropic stream usage.** Compute the fallback input-token
  estimate from the provider/model that Router actually opens, including after
  pre-commit fallback, instead of independently re-resolving the requested bare
  alias through a stale catalog owner.
- **Request presence and Responses validation.** Preserve temperature omission
  through Chat, Responses, and Gemini while retaining explicit values. Copilot
  Responses rejects explicit temperature before provider or SSE commitment,
  and OpenAI Responses accepts only the currently supported
  `reasoning.effort` member instead of ignoring unsupported siblings.
- **Candidate-bound Anthropic thinking.** Resolve thinking budgets and support
  from the immutable capabilities/output-token snapshot of the same planned
  candidate that executes the request, including when providers expose the same
  bare upstream alias.
- **Copilot Responses terminal snapshots.** Recover missing text deltas from
  `response.output_text.done`, append only a consistent missing suffix, keep
  output/content parts isolated, and classify conflicting or malformed
  snapshots as typed upstream-protocol failures. Preserve reasoning output
  indices and completion boundaries so interleaved or late-arriving reasoning
  IDs stay atomically paired with their summaries and encrypted content.
- **Copilot reasoning stream compatibility.** Correlate Responses reasoning
  summary events by output/summary index instead of Copilot's per-event opaque
  IDs, and bind replayable reasoning identity only from the final canonical
  `id` plus `encrypted_content` pair. Chat streams now retain the usage-only
  event that Copilot sends after the terminal choice.
- **Claude hidden-reasoning saturation.** Treat a known reasoning-capable
  Copilot Claude response with no choices as length-limited only when token
  usage exactly exhausts the effective explicit enabled-thinking budget (with
  no overriding effort) or reaches the output cap. Other empty 2xx responses
  remain typed upstream-protocol failures.
- **Typed OpenAI refusal preservation.** Keep assistant refusal history and
  non-stream/stream refusal output distinct from ordinary text through OpenAI
  Chat, the Responses bridge, and Copilot parsing. Anthropic and Gemini map it
  to text only at protocol boundaries that lack a refusal wire type.
- **Authoritative Copilot catalog contracts.** Use one strict catalog parser for
  operation support and model materialization; strictly validate present names,
  picker flags, capability types, positive token limits, and reasoning-tier
  allowlists; renew stale snapshots; and defensively copy cached model data.
  Accept Copilot's catalog-advertised `minimal` reasoning tier as the bottom of
  the ordered effort ladder, preserve it through Chat, Responses, and Anthropic
  request boundaries, and keep unknown tiers strict. `minimal` has no implicit
  token-budget mapping, so sub-`low` budgets remain invalid rather than being
  silently promoted or guessed. Preserve Copilot's known catalog-only `none`
  sentinel without adding it to public request schemas, budget conversion, or
  downward tier selection; other unknown catalog strings remain protocol errors.
- **Beta-native Anthropic token validation.** Return an Anthropic
  `invalid_request_error` instead of an internal 500 for malformed
  `thinking.budget_tokens` values. The beta-native route now requires present
  budgets and `max_tokens` to be positive, non-boolean integers and enforces
  `budget_tokens < max_tokens`; omitted budgets continue to use the configured
  server default.

---

## v0.5.4 (2026-07-10)

### Fixes

- **Anthropic manual thinking with effort.** Preserve and normalize the
  protocol-required `thinking.budget_tokens` when `thinking.type="enabled"`
  and `output_config.effort` are both present across standard and beta-native
  routes. Copilot-native requests also map effort to the closest tier
  advertised by the live model catalog, preventing unsupported values such as
  Opus 4.6 `xhigh`.

---

## v0.5.3 (2026-07-10)

### Changes

- **Responses bridge configuration in Docker Compose.** Pass
  `ROUTER_MAESTRO_EXPERIMENTAL_RESPONSES_API` through the production Compose
  service and document the opt-in environment variable in `.env.example`.

### Fixes

- **Anthropic adaptive effort passthrough (#120).** Preserve typed
  `output_config.effort` through standard and beta-native Anthropic routes and
  prefer it over conflicting adaptive thinking budgets. Manual enabled thinking
  retains its required normalized budget. Requests without effort retain the
  existing `budget_tokens` fallback. Copilot catalog parsing now also accepts the
  structured reasoning-effort capability shape so supported `xhigh`/`max` tiers
  are not unnecessarily downgraded.

- **Cross-provider request fidelity (#119).** Convert OpenAI-style tools and
  tool choices to Anthropic-native wire shapes, preserve Gemini `top_p` and
  stop sequences, and return a non-retryable 501 when a provider does not
  support the Responses API.

- **Streaming choices, usage, and audit finalization (#119).** Process every
  Copilot SSE choice so split text and tool-call deltas are retained, preserve
  usage-only chunks from OpenAI-compatible providers, and finalize stream
  audit state on both success and provider failure.

- **Responses special tool calls (#119).** Preserve non-streaming Copilot
  `custom_tool_call` and `tool_search_call` outputs in their native Responses
  wire shapes instead of treating them as ordinary function calls.

- **Admin configuration and Copilot OAuth login (#119).** Apply priority
  updates immediately by refreshing router state and persist Copilot's
  returned API endpoint during OAuth login.

- **Sensitive config validation logs (#119).** Avoid logging validation input
  values that may contain credentials while retaining the fallback to default
  configuration.

---

## v0.5.0 (2026-07-07)

### Features

- **Stream Pipeline & Guards.** Unified `RequestPipeline` wired into all 5
  streaming routes (Anthropic, Anthropic-beta passthrough, OpenAI Chat,
  Responses, Gemini). Guards and audit tracing share a single per-request
  pipeline instance.

- **Leak Guard.** Detects Claude Code control envelope leaks
  (`<task-notification>`, `<teammate-message>`, `<channel>`,
  `<cross-session-message>`, `<tick>`) using O(1)-state character-fed
  matchers with code-fence awareness. Control envelopes abort the stream so
  the client retries; `<invoke>` tool call leaks are recovered into
  structured `tool_use` at stream end.

- **Runaway Guard.** Volume circuit-breaker that aborts streams producing
  excessive tiny fragments (degenerate generation) or exceeding an absolute
  byte ceiling (default 10MB).

- **Beta Header Auto-Strip.** Configurable removal of `anthropic-beta`
  tokens before forwarding upstream. Supports trailing-wildcard patterns
  (e.g. `"output-128k-*"`). Configured via `priorities.json` → `beta_strip`.

- **Per-request Audit Tracing.** Optional per-request JSON capture of the
  full request/response cycle. Activate with `ROUTER_MAESTRO_TRACE=1` or
  `audit.enabled: true` in `priorities.json`. Writes 4 files per request
  to `~/.local/share/router-maestro/traces/{request_id}/`.

### Fixes

- **Server hang under sustained load.** The integration test server (and
  production under heavy use) would freeze after ~30 requests because the
  subprocess stdout pipe buffer filled and blocked the event loop. Fixed by
  using `DEVNULL` for the test harness and adding HTTP/2 client recycling
  (5-minute max age) + connection error recovery with automatic client
  recreation in production.

- **HTTP/2 connection resilience.** `RemoteProtocolError`, `PoolTimeout`,
  and `ConnectError` on the Copilot HTTP/2 client now trigger an automatic
  client recycle + single retry instead of propagating as 500s.

- **Token refresh timeout.** Shortened from 240s to 30s so a slow GitHub
  token exchange doesn't block all requests behind the refresh lock.

- **App shutdown cleanup.** Provider HTTP clients are now properly closed
  during server shutdown (lifespan handler).

---

## v0.4.3 (2026-07-06)

### Features

- **`context update` command.** New `router-maestro context update <name>
  --endpoint <url> [--api-key <key>]` for partial updates to an existing
  context. Fixes the workflow where users mapping Docker to a non-default
  host port had no way to change the endpoint without deleting and
  recreating the context.

---

## v0.4.2 (2026-07-05)

### Fixes

- **Anthropic-beta passthrough: strip unknown fields + signature retry.**
  Unknown request fields (`context_management`, `output_config`, etc.) are
  stripped via an accepted-fields whitelist before forwarding to Copilot's
  native endpoint. On 400 + signature error, history thinking blocks are
  stripped and the request is retried once (handles the standard→beta route
  transition case where cached thinking signatures become invalid).

---

## v0.4.1 (2026-07-04)

### Fixes

- **Improved logging in Anthropic routes.** Better debug logging for request
  routing decisions and thinking budget resolution.

- **Integration test reliability.** Increased reasoning matrix timeout to
  480s for slow Copilot thinking responses.

---

## v0.4.0 (2026-07-03)

### Features

- **Anthropic beta native passthrough.** New `/api/anthropic/beta/v1/messages`
  endpoint that forwards Claude model requests directly to GitHub Copilot's
  native Anthropic Messages API — no Anthropic→OpenAI→Anthropic translation.
  Non-Claude models automatically fall back to the existing translation-based
  handler. Supports thinking/reasoning, streaming, tool calls, and
  count_tokens natively.

### Fixes

- **`<invoke>` tool call recovery in streaming.** When Copilot-served Claude
  models leak tool calls as `<invoke>` XML text in streaming responses, they
  are now recovered into structured `tool_use` blocks at stream end.

- **Code-span safety for invoke recovery.** Fixed a bug where code-span
  stripping could corrupt the parameter values inside `<invoke>` blocks by
  masking invoke spans before computing code ranges.

---

## v0.3.28 (2026-06-30)

### Fixes

- **Copilot 401/403 retry-once.** Transient auth rejections (server-side token
  invalidation, clock skew, upstream quota bursts) now trigger a forced Copilot
  token re-mint and a single retry instead of hard-failing. If the retry also
  fails, the error is marked `retryable` so the router can fall back to other
  providers. `list_models` serves the stale model cache on unrecoverable token
  errors instead of returning an empty list.

- **Multi-header auth acceptance.** The API middleware now accepts the request
  when *any* credential header matches (`Authorization`, `x-api-key`,
  `x-goog-api-key`), fixing 401s from clients like Claude Code that send both
  an OAuth bearer and the correct API key simultaneously.

---

## v0.3.27 (2026-06-23)

### Features

- **HTTP observability foundation.** Added a top-level Prometheus `/metrics`
  endpoint with HTTP request counters, HTTP duration histograms, optional
  `ROUTER_MAESTRO_METRICS_TOKEN` protection, and `X-Request-ID` response
  headers so failed requests can be correlated with server logs. Streaming
  durations are measured through final body send, and metrics labels are kept
  low-cardinality.

---

## v0.3.25 (2026-06-16)

### Maintenance

- **Remove dead 1M-context and reasoning effort-suffix adaptation logic (#103).**
  GitHub Copilot dropped its dedicated Opus 4.6/4.7 suffix variants (`-1m`,
  `-1m-internal`, `-high`, `-xhigh`), so the runtime rewrite chains that
  targeted those model names were permanently no-ops and have been removed:
  the `context-1m` beta-header rewrite path (`find_extended_context_model` /
  `find_extended_context_variant`) and the reasoning effort-suffix variant path
  (`find_reasoning_variant` / `rewrite_to_reasoning_variant` and its three route
  call sites). The 4.6/4.7 `[1m]` CLI config keys now map straight to their base
  catalog ids — matching the existing 4.8/sonnet-4.6 handling — since those base
  entries already advertise a 1M context window, leaving the `[1m]` suffix to
  only raise Claude Code's auto-compact threshold. Base-model `reasoning_effort`
  injection for 4.6/4.7/sonnet-4.6 is unchanged. Net −525 lines; full unit suite
  and the live integration matrix pass.

---

## v0.3.24 (2026-06-09)

### Fixes

- **Windows compatibility: guard `os.fchmod` in config/auth writes (#102).**
  `os.fchmod` is POSIX-only, so the first config or auth write on Windows
  (e.g. `router-maestro config`) crashed with
  `module 'os' has no attribute 'fchmod'`. The owner-only write now skips the
  chmod when `os.fchmod` is unavailable: POSIX still locks the file to `0o600`,
  while on Windows the POSIX permission bits do not apply and `tempfile.mkstemp`
  already restricts the file to the creating user via the parent directory ACL.

---

## v0.3.23 (2026-06-08)

### Fixes

- **Codebase review batch — correctness, security, and streaming hardening (#97).**
  - `tool_choice` translation now handles the typed `AnthropicToolChoice` object;
    previously it always resolved to `None`, so forced/any/specific tool choice
    was silently dropped on every Anthropic request.
  - Responses streaming hoists the response id/timestamp so an early provider
    error emits a clean `response.failed` event instead of a silent empty stream.
  - Native Anthropic streaming now surfaces tool calls, usage, thinking, and the
    real stop reason (previously only text deltas with a hardcoded `stop`).
  - Replayed assistant `thinking` blocks are dropped from OpenAI-format content
    so multi-turn history is no longer poisoned with raw reasoning text.
  - Config and auth files are written atomically (temp file + `os.replace` +
    `fsync`) and load behind JSON/validation error handling, so a corrupt or
    non-object file can't crash startup or lose credentials.
  - Copilot token refresh is serialized with a lock and saved off the event loop;
    API-key comparison is constant-time over UTF-8 bytes (non-ASCII keys → 401,
    not 500); streaming error paths emit `data: [DONE]`; thinking budgets that
    exceed output headroom resolve to disabled instead of an invalid value;
    OAuth session state uses an async lock; admin errors no longer leak raw
    exception text.

---

## v0.3.22 (2026-06-08)

### Fixes

- **Claude Code 2.1 mid-conversation system blocks are accepted (#95).** Handle the
  Claude Code 2.1 beta that interleaves `system` content mid-conversation.

### Chores

- Bump `softprops/action-gh-release` to v3 in the release workflow (#94).

---

## v0.3.21 (2026-06-08)

### Features

- **`reasoning_effort=max` and 1M-context keys for Opus 4.8 / Sonnet 4.6 (#92).**
  Add `max` (and `xhigh` where advertised) to the shared reasoning ladder and
  drive Copilot's catalog-advertised top tier instead of a hardcoded `high`, so
  Opus 4.6/4.7/4.8 reasoning requests are no longer silently downgraded.

---

## v0.3.20 (2026-06-04)

### Fixes

- **Auto-compact prompt handles native 1M model keys (#90).** Adjust the CLI
  auto-compact prompt so it behaves correctly for models exposed with native
  1M-context keys.

---

## v0.3.19 (2026-06-04)

### Fixes

- **Auto-compact window aligns with Copilot's picker display (#88).** Use the
  model's context window so the auto-compact upstream value matches what
  Copilot's picker shows.

---

## v0.3.18 (2026-06-04)

### Features

- **Prompt for `CLAUDE_CODE_AUTO_COMPACT_WINDOW` after model selection (#86).**
  The CLI now offers to configure the auto-compact window once a model is chosen.

---

## v0.3.17 (2026-06-04)

### Fixes

- **Revert integer cache-token fields on Anthropic responses (#84).** Reverts the
  v0.3.16 change (#82), which caused a regression.

---

## v0.3.16 (2026-06-04)

### Fixes

- **Emit integer cache-token fields on Anthropic responses (#82).**
  _(Reverted in v0.3.17.)_

### Documentation

- Simplify README onboarding and clarify the API-key concept (#81).
- Clarify deployment API-key setup (#80).

### Tests

- Expand the live integration matrix.

---

## v0.3.15 (2026-05-21)

### Fixes

- **GitHub Copilot requests now honor endpoint metadata from the token response.**
  Router-Maestro persists Copilot's advertised API endpoint during login and token
  refresh, then uses that endpoint for chat, model listing, and Responses API calls.
  Copilot requests also carry the expanded compatibility headers, `X-Initiator`,
  recursive Responses vision detection, and a narrower retry/backoff path for
  transient token-refresh failures.
- **Local integration tests now run the full Copilot model matrix by default.**
  `make integration-test` covers the full available Copilot matrix unless
  `RM_INTEGRATION_MAX_MODELS=<N>` is set intentionally. The matrix now gives
  reasoning-heavy Gemini models enough output budget and avoids exposing
  completion-only Copilot catalog entries as Router-Maestro chat models.

---

## v0.3.14 (2026-05-21)

### Fixes

- **Provider routing and compatibility paths are covered by live local validation.**
  Added a local-only integration suite that starts Router-Maestro, reuses existing
  local config/auth, and calls the real GitHub Copilot backend across OpenAI Chat,
  OpenAI Responses, Anthropic Messages/count_tokens, Gemini generateContent/stream/countTokens,
  streaming, tool calls, usage accounting, and a configurable Copilot model matrix.
  These tests run only via `make integration-test`; use
  `RM_INTEGRATION_MAX_MODELS=0 make integration-test` for the full model matrix.
- **GitHub Copilot tool-call responses now report the correct finish reason.**
  Copilot can return `tool_calls` while still marking the choice as `stop`; Router-Maestro
  now normalizes those non-streaming and streaming responses to `tool_calls` so OpenAI,
  Anthropic, and Gemini compatibility layers preserve tool-use semantics.
- Hardened review findings around provider-scoped fuzzy routing, streaming fallback,
  authenticated route configuration errors, owner-only config/auth file writes, OpenAI
  request option passthrough, Anthropic tool conversion, and model-list routing through
  the singleton router.

---

## v0.3.13 (2026-05-21)

### Fixes

- **GitHub Copilot token usage now reaches clients across the affected response paths.**
  Copilot chat streaming now requests upstream usage chunks with
  `stream_options: {"include_usage": true}`, and the OpenAI Chat streaming route emits
  usage-only chunks instead of dropping them. OpenAI Chat usage now preserves
  `prompt_tokens_details` and `completion_tokens_details`, and non-streaming Responses API
  responses preserve `input_tokens_details` and `output_tokens_details`.
- Ignore the local `.codex/` project config directory so generated Codex settings do not show
  up as untracked repository files.

---

## v0.3.11 (2026-05-13)

### Fixes

- **MCP `function_call` round-trips finally work end-to-end (Kusto, ado-mcp, context7, …).** v0.3.8/9/10 each tried to preserve the `namespace` field along the assistant→model→assistant path, and each failed because the field was already gone by the time their fix-points executed. The actual root cause was upstream of every previous fix: `ResponsesFunctionCallInput` in `schemas/responses.py` is a Pydantic v2 `BaseModel`, which **silently drops unknown fields by default**. When Codex CLI POSTed a `function_call` item with `{type, call_id, name, arguments, status, namespace}`, FastAPI parsed it through that schema and the `namespace` field was discarded *before* `convert_input_to_internal` ever saw it. Every "namespace preservation" added in v0.3.8/9/10 was reading from a dict that had already been stripped at the request boundary. Fix: add `model_config = ConfigDict(extra="allow")` to `ResponsesFunctionCallInput` (and `ResponsesFunctionCallOutput` for symmetry), plus declare `namespace: str | None = None` explicitly so it shows up in `model_dump()`. Three new schema-level regression tests (`test_pydantic_input_model_preserves_namespace`, `test_pydantic_input_model_preserves_unknown_extras`, `test_responses_request_preserves_namespace_through_full_parse`) drive the schema directly — these would have caught the bug in v0.3.8 if they'd existed.
  - Lesson worth keeping: when a Pydantic schema sits on a request boundary, ALL field-preservation tests must drive the schema, not bypass it. Calling `convert_input_to_internal` with a hand-built dict (as the v0.3.8 tests did) skipped the very layer that was dropping the field.

---

## v0.3.10 (2026-05-13)

### Fixes

- **MCP `function_call` round-trips no longer drop the `namespace` field mid-stream.** v0.3.8 added namespace preservation on the dataclass and v0.3.9 stopped dropping the namespace tool registry, but Kusto MCP still 400'd with `Missing namespace for function_call 'execute_query'. It does not exist in the default namespace. Round-trip the model's function_call item with its namespace field included.` The remaining bug was in the SSE event ordering inside `copilot.py`: Copilot CAPI sends function_call events in the order `output_item.added` → `function_call_arguments.delta` × N → `function_call_arguments.done` → `output_item.done`, and the **`namespace` field is only present on the final `output_item.done` event** (matching codex's `ev_function_call_with_namespace` test fixture in `codex-rs/core/tests/common/responses.rs:829-844`). The streaming parser was emitting the `ResponsesToolCall` on `function_call_arguments.done` and popping the bookkeeping entry, so when `output_item.done` arrived with the namespace, the fallback `if fc is not None` branch never ran. Emission is now deferred to `output_item.done` for all function_call items, with the in-progress dict kept alive (`pending_fcs.get` instead of `pop`) on `function_call_arguments.done`. The namespace, arguments, and item identity all come from the canonical `output_item.done` payload, with the bookkeeping dict only used as a fallback for sparse items. A new regression test (`test_emission_deferred_until_output_item_done`) reproduces the exact production wire shape that v0.3.8 and v0.3.9 missed.

---

## v0.3.9 (2026-05-13)

### Fixes

- **MCP tool registries (Kusto, ado-mcp, context7, …) actually reach the model now.** v0.3.8 preserved the `namespace` field on `function_call` round-trips, but the underlying MCP tool calls still 400'd with `Missing namespace for function_call 'execute_query'. It does not exist in the default namespace.` because we were silently dropping the namespace tool registry itself from the request. The Codex `/responses` request carries tools shaped as `{"type": "namespace", "name": "mcp__kusto_mcp__", "tools": [{"type": "function", "name": "execute_query", ...}, ...]}` — a wrapper around the actual function definitions. We were filtering ALL `type: "namespace"` items out (added in an earlier release to suppress a `Missing required parameter: 'tools[N].tools'` 400 from Copilot), so the model received `tool_search_call` results referencing tools Copilot's request validator had no record of. The filter now keeps namespace items that carry a non-empty inner `tools` array (the legitimate registry shape) and only drops the empty/missing variants that were the original 400's actual cause.

---

## v0.3.8 (2026-05-13)

### Fixes

- **MCP tool calls (Kusto, ado-mcp, context7, …) no longer 400 mid-stream.** v0.3.7 unblocked Codex's MCP discovery via `tool_search`, so the model could finally see and call namespaced MCP tools — but the very next turn died with `Copilot API error: 400 - Missing namespace for function_call 'execute_query'. It does not exist in the default namespace. Round-trip the model's function_call item with its namespace field included.` Copilot CAPI attaches a `namespace` field (e.g. `"kusto"`) to MCP-routed `function_call` items; Codex echoes that field back on the next turn so Copilot can resolve which MCP server owns the tool. Router-Maestro stripped the field at three points — `copilot.py`'s `output_item.added`/`output_item.done` parsers, the `_extract_tool_calls` non-streaming path, and `responses.py`'s `convert_input_to_internal()` — because each layer used an explicit field whitelist. The whitelists now include `namespace`, the `ResponsesToolCall` dataclass carries it through, and `make_function_call_item` emits it on the wire when present (and omits the key entirely when absent, so non-MCP tool calls keep their old shape and Copilot doesn't see a literal `null`).
  - Reference: agent-maestro uses zod `looseObject()` (`agent-maestro/src/server/schemas/openai.ts:541-548`) which preserves unknown fields automatically — the same dynamic that protected it from this bug.

---

## v0.3.7 (2026-05-13)

### Fixes

- **Codex's `tool_search` (MCP discovery) actually works now.** v0.3.5 unblocked gpt-5.5 by forwarding Copilot's `tool_search_call` events as `function_call(name="tool_search")` items. That was wrong: Codex's tool dispatcher (`codex-rs/core/src/tools/router.rs`) matches on `ResponseItem::ToolSearchCall` specifically — the function-call shape with `name="tool_search"` is looked up in Codex's function-tool registry, finds nothing (because `tool_search` is a top-level tool type, not a function), and the call gets silently aborted. Codex writes `function_call_output: 'aborted'` to the conversation, the model sees the abort, retries verbatim, and loops forever. The route now emits an actual `tool_search_call` item with `execution: "client"` and a dict-shaped `arguments` payload, matching the wire format codex's SSE parser asserts on (`codex-rs/codex-api/src/sse/responses.rs::parses_tool_search_call_items`). This restores `/init`, MCP discovery, and any other gpt-5.x flow that goes through `tool_search`.
  - Internal: `ResponsesToolCall` gained a `kind: Literal["function", "custom", "tool_search"]` field that drives the route's branch selection. The legacy `is_custom: bool` is now a derived `@property` so existing call sites (and any out-of-tree consumers) keep working.

---

## v0.3.6 (2026-05-13)

### Fixes

- **Streaming responses no longer crash with `Internal server error` when log messages contain bracket-syntax.** v0.3.5 made it more likely we'd hit a latent bug introduced earlier: the console `RichHandler` was configured with `markup=True`, so any log line containing user-supplied content with bracket sequences that look like Rich markup tags (e.g. Codex file references like `[/Users/likanwen/.codex/config.toml:55]` echoed back inside the request payload that `copilot.py` debug-logs at `responses_completion_stream`) raised `MarkupError` from inside `logger.debug()`. The exception propagated out of the `async for chunk in stream` loop in `routes/responses.py` and aborted the SSE response after ~20ms, surfacing to the client as `stream disconnected before completion: Internal server error`. The handler is now created with `markup=False`, so log messages are emitted as literal text — no behavior change for our own log calls (we never used Rich markup tags in log strings) and a regression test pins it down.

---

## v0.3.5 (2026-05-13)

### Fixes

- **gpt-5.5 via Codex no longer stops mid-task during exploration.** v0.3.4 fixed `apply_patch`-driven stalls; this release fixes the next variant — gpt-5.5 stopping after only "Explored" some files (e.g. when the user runs Codex's `/init`). Codex CLI ≥ v0.130 registers a `tool_search` tool (`type: "tool_search"`, `execution: "client"`) so the model can dynamically discover MCP tools; gpt-5.5 invokes it via `output_item.done` items of type `tool_search_call`, which the Copilot provider had no branch for. The event was silently bucketed into `unknown_event_counts`, Codex never received a tool call, the model "explored, said it would search, then ended the turn." The provider now translates `tool_search_call` into a regular `function_call` named `tool_search` (JSON-encoded arguments), which the route emits as standard `response.function_call_arguments.*` + `output_item.done` events — the shape Codex's client-side `tool_search` executor expects.

- **Reasoning items echoed back across turns are explicitly preserved.** `convert_input_to_internal()` now has a dedicated `type: "reasoning"` branch that forwards `id`, `summary`, and (when present) `encrypted_content` upstream — mirroring vscode-copilot-chat's `extractThinkingData` pattern. Previously these items hit a generic fallback that worked for most shapes but didn't normalize the field set, so non-Codex clients echoing slightly different reasoning shapes could leak unknown sibling fields to Copilot. This is preparation for stateful Copilot models: today Copilot CAPI for gpt-5.5 returns empty reasoning items (no encrypted content), but the input-side handler will round-trip cleanly the moment Copilot starts honoring `include: ["reasoning.encrypted_content"]`.

- **`unhandled event types` warning is no longer noisy.** Five upstream events that the route synthesizes its own equivalents from (`response.created`, `response.in_progress`, `response.content_part.added`, `response.content_part.done`, `response.output_text.done`) and one benign `output_item.done:message` are now filtered out of the diagnostic. The warning fires only when an event type genuinely needs attention, making future stream-shape regressions easier to spot.

---

## v0.3.4 (2026-05-13)

### Fixes

- **`router-maestro config codex` no longer writes invalid project-level keys.** Selecting project-level scope used to dump `model_provider` and `[model_providers.router-maestro]` into `./.codex/config.toml`, which Codex CLI 0.130+ rejects with `Ignored unsupported project-local config keys`. Project-level configs now contain only the `model = "..."` override (and inherit the provider definition from `~/.codex/config.toml`); re-running the command also self-heals existing project files written by older releases, while leaving any user-added providers untouched.

- **gpt-5.5 via Codex no longer stops mid-task before writing files.** Three gaps were causing the Responses-API stream to silently drop most of the model's output when used through Codex's `apply_patch` flow:
  1. **Custom tools were unhandled.** Codex registers `apply_patch` as a `type: "custom"` tool. gpt-5.5 streamed the patch body via `response.custom_tool_call_input.delta` (hundreds of events per call), and the Copilot provider had no branch for them — every byte of the patch was discarded, so Codex saw zero tool calls and aborted. The provider now recognizes `custom_tool_call` items, accumulates the input deltas, and the route forwards them as `custom_tool_call` events with raw `input` (not JSON `arguments`) so Codex parses them correctly.
  2. **Reasoning summaries from CAPI models were dropped.** Copilot CAPI delivers `gpt-5.x` chain-of-thought inside `output_item.done.item.summary[]` rather than as `reasoning_summary_text.delta` events. The provider now reads the summary array on `output_item.done` and forwards it as thinking chunks, with a `received_delta_summary` guard so BYOK models that stream both don't get duplicated.
  3. **`reasoning.encrypted_content` was not requested.** The Responses payload now sets `include: ["reasoning.encrypted_content"]`, matching the upstream vscode-copilot-chat reference client, so reasoning state can round-trip across turns.

  The provider also logs a one-line `unhandled event types` warning when the upstream stream contains events the bridge doesn't recognize, so future stream-shape changes are easier to spot.

---

## v0.3.3 (2026-05-08)

### Fixes

- **Streaming 4xx errors now carry the upstream response body.** When a Copilot or OpenAI-compatible upstream returned a 4xx during a streaming chat, `response.raise_for_status()` fired before the body was iterated. Reading `response.text` on a streamed-but-unread response raises `httpx.ResponseNotRead`, which the shared error helper silently swallowed — so logs and SSE `error` events showed `Copilot stream API error: 400 -` with no detail. The body is now pulled inside the `async with client.stream(...)` block, so both the log and the client's SSE error event include the actual upstream payload (e.g. `{"error":{"message":"Could not process image"}}`). Affects `chat_completion_stream` on `CopilotProvider` and the shared `OpenAIChatProvider` streaming path.

---

## v0.1.37 (2026-04-24)

### Fixes

- **`ROUTER_MAESTRO_LOG_LEVEL` is no longer silently clobbered by the CLI.** `router-maestro server start --log-level` previously hardcoded its default to `INFO` and then wrote that default into `ROUTER_MAESTRO_LOG_LEVEL` before the FastAPI app read it. Setting the env var (e.g. in `docker-compose.yml`) had no effect unless you also passed the flag. The CLI option now defaults to whatever `ROUTER_MAESTRO_LOG_LEVEL` already contains, so Docker / systemd users can flip the level via env without changing the launch command.

---

## v0.1.36 (2026-04-23)

### Features

- **Catalog-driven `reasoning_effort` dispatch on Copilot.** Read each model's `capabilities.supports.reasoning_effort` allowlist from Copilot's `/models` response and use it as the source of truth when picking which effort tier to send. When the desired tier isn't offered, step to the nearest available (prefer next higher, else next lower). The old hardcoded heuristic stays as a fallback when the catalog is silent. As a side effect, `gemini-3*` / `gpt-5-mini` / `gpt-5.4-mini` get correct reasoning routing without further code changes — and any future tier opened upstream (e.g. `high` on opus-4.7) will be picked up automatically.

---

## v0.1.35 (2026-04-23)

### Features

- **Claude reasoning passthrough on Copilot.** Surface upstream chain-of-thought back to Anthropic-compatible clients as `thinking` content blocks, with `thinking_delta` + `signature_delta` SSE events for streaming. Mirrors vscode-copilot-chat's field discovery (`reasoning_text` / `cot_summary` / `thinking` for text; `reasoning_opaque` / `cot_id` / `signature` for the signature). Gated behind explicit `thinking={type:"enabled"|"adaptive"}` so traces never leak to clients that didn't ask for them.

### Fixes

- **Per-Claude-family reasoning dispatch on Copilot.** `apply_copilot_chat_reasoning` now sends `reasoning_effort` (not `thinking_budget`) for `claude-opus-4.7` / `claude-opus-4.6*` / `claude-sonnet-4.6` — the Copilot gateway's actual control surface for those models. `opus-4.7` only accepts `medium` so we clamp; older models (`4.5`, `sonnet-4`, `haiku-4.5`) send neither field.
- Lower effort thresholds (`low=1024`, `medium=4096`, `high=8192`, `xhigh=16384`) so it's easier to reach the higher tiers — Copilot is free unlimited.
- Tolerate `choices=[]` with `completion_tokens>0` as a thinking-only success — but only on a reasoning-capable Claude AND when the client opted into thinking. Otherwise keep the 500 path so malformed upstream responses stay visible.
- Bump non-streaming HTTP read timeout 120s → 240s. `claude-opus-4.6` / `claude-sonnet-4.6` at high effort routinely take >2min on Copilot's side.

### Docs

- Drop hardcoded production domain from `CLAUDE.md`.

---

## v0.1.34 (2026-04-23)

### Fixes

- Per-model reasoning dispatch on Copilot's `/chat/completions` endpoint
  - Previously the chat path blindly forwarded `thinking_budget`, which the Copilot gateway rejects with `400 invalid_thinking_budget` for OpenAI reasoning models (`gpt-5*`, `o1`, `o3`, `o4`). This broke clients that send Anthropic-style `thinking` (e.g. Cherry Studio → `gpt-5.x`).
  - New `apply_copilot_chat_reasoning()` routes by model family: Claude keeps `thinking_budget`, GPT-5 / o-series get `reasoning_effort` (with `xhigh` preserved natively — Copilot accepts it), GPT-4 / Gemini omit both fields.
  - `gpt-5.4*` requires `max_completion_tokens` instead of `max_tokens`; the helper rewrites the field automatically.

### Logging

- Copilot chat / streaming now log `thinking_budget` and `reasoning_effort` (both incoming `ChatRequest` values and the resolved outbound payload values) at DEBUG, so operators can verify what was actually sent to the gateway.

---

## v0.1.33 (2026-04-20)

### Chores

- Re-release of v0.1.32 after a PyPI upload conflict left v0.1.32 unpublishable (no functional change)
- Apply `ruff format` to `providers/copilot.py` and `tests/test_reasoning_effort.py` ([#46](https://github.com/MadSkittles/Router-Maestro/pull/46))

---

## v0.1.32 (2026-04-20)

### Features

- End-to-end `reasoning_effort` / `thinking` passthrough across all entrypoints ([#44](https://github.com/MadSkittles/Router-Maestro/pull/44))
  - OpenAI Chat (`/api/openai/v1/chat/completions`), Responses (`/api/openai/v1/responses`), and Anthropic Messages now all accept and forward reasoning intensity
  - New `xhigh` extension level (24000 budget); auto-downgrades to `high` for OpenAI/Copilot upstreams that reject it
  - New shared `utils/reasoning.py` module with `effort_to_budget` / `budget_to_effort` mapping
  - OpenAI native provider now writes `reasoning_effort` into the upstream payload (previously dropped)

### Fixes

- Drop Codex CLI `namespace` tools before sending to Copilot ([#45](https://github.com/MadSkittles/Router-Maestro/pull/45))
  - Codex CLI groups MCP servers as `tools[].type="namespace"` entries; Copilot's Responses API rejects these with `Missing required parameter: 'tools[N].tools'`, breaking every Codex turn
  - Add `"namespace"` to `CopilotProvider.UNSUPPORTED_TOOL_TYPES` so the existing filter strips them
  - Side effect: Codex's MCP servers are not exposed through Copilot until a real MCP proxy is added

---

## v0.1.31 (2026-04-20)

### Fixes

- Accept Anthropic `document` content blocks (e.g. PDF attachments) in user messages and `tool_result` content ([#43](https://github.com/MadSkittles/Router-Maestro/pull/43))
  - Add `AnthropicDocumentBlock` / `AnthropicDocumentSource` to the user-content and tool_result-content unions, fixing a 422 `body.messages.*.content.str: Input should be a valid string` when Claude Code sent PDFs
  - Translate document blocks through `_extract_multimodal_content` in Anthropic-native shape so `AnthropicProvider` forwards them upstream verbatim
  - Documents nested inside `tool_result.content` are injected as a follow-up user message, mirroring the existing image behaviour

---

## v0.1.30 (2026-04-08)

### Fixes

- Suppress `KeyboardInterrupt` traceback when pressing Ctrl+C during CLI startup ([#42](https://github.com/MadSkittles/Router-Maestro/pull/42))
  - Add lightweight `cli/entry.py` wrapper with lazy import inside `try/except KeyboardInterrupt`
  - Ctrl+C during module import now exits cleanly with code 130 instead of dumping a full stack trace

---

## v0.1.29 (2026-04-02)

### Fixes

- Passthrough images from Anthropic `tool_result` to OpenAI format instead of silently dropping them ([#41](https://github.com/MadSkittles/Router-Maestro/pull/41))
  - Images in tool results are now extracted and injected as a follow-up user message with OpenAI multimodal `image_url` format
  - All images from multiple tool results are collected and appended after all tool messages to avoid interleaved `tool`/`user` message sequences that OpenAI rejects

---

## v0.1.28 (2026-03-31)

### Fixes

- Rename 1M option display name to "Opus 4.6 1M (Auto-activated)" to better distinguish from the internal provider model key ([#40](https://github.com/MadSkittles/Router-Maestro/pull/40))

---

## v0.1.27 (2026-03-31)

### Fixes

- Prepend `claude-opus-4-6[1m]` option at the top of the model list instead of the bottom ([#39](https://github.com/MadSkittles/Router-Maestro/pull/39))

---

## v0.1.26 (2026-03-31)

### Features

- Add Opus 4.6 1M context option to `config claude-code` wizard ([#38](https://github.com/MadSkittles/Router-Maestro/pull/38))
  - When `github-copilot/claude-opus-4.6-1m` is available, offers `claude-opus-4-6[1m]` as a selectable model that activates Claude Code's native 1M context window
  - Extracted `_fetch_models`, `_display_models`, and `_maybe_inject_opus_1m` for better testability
  - Out-of-range model selection now warns instead of silently falling back to auto-routing

### Documentation

- Highlight 1M context support and fuzzy model matching in README features
- Add ripgrep preference note to CLAUDE.md

---

## v0.1.25 (2026-03-31)

### Bug Fixes

- Fix 500 Internal Server Error caused by lone UTF-16 surrogate characters in request messages ([#37](https://github.com/MadSkittles/Router-Maestro/pull/37))
  - Sanitize message content in CopilotProvider to replace lone surrogates (e.g. `\udc8d`) before httpx JSON serialization

### Documentation

- Replace ASCII architecture diagram with Mermaid ([#36](https://github.com/MadSkittles/Router-Maestro/pull/36))
- Rewrite README deployment section for clarity ([#35](https://github.com/MadSkittles/Router-Maestro/pull/35))

---

## v0.1.24 (2026-03-15)

### Bug Fixes

- Fix streaming tool call matching to use `output_index` instead of `item_id`
  - Copilot obfuscates/encrypts item IDs differently across SSE events in the same stream, making ID-based matching impossible
  - `output_index` is consistent across `output_item.added`, `arguments.delta`, `arguments.done`, and `output_item.done` events

---

## v0.1.23 (2026-03-15)

### Bug Fixes

- Fix parallel tool call state corruption in Responses API streaming ([#34](https://github.com/MadSkittles/Router-Maestro/pull/34))
  - Replace single-state `current_fc` tracker with `pending_fcs` dict keyed by item ID, so concurrent tool calls are tracked independently
- Fix duplicate/orphaned delta events with mismatched IDs in streaming tool calls ([#34](https://github.com/MadSkittles/Router-Maestro/pull/34))
  - Remove `tool_call_delta` emission from copilot provider and dead handler in responses route; the complete tool call path already reconstructs the full SSE event sequence

---

## v0.1.22 (2026-03-15)

### Features

- Add `CLAUDE_CODE_ENABLE_LSP` environment variable to `config claude-code` generator ([#33](https://github.com/MadSkittles/Router-Maestro/pull/33))
  - Enables LSP support by default in generated Claude Code settings

---

## v0.1.21 (2026-03-15)

### Bug Fixes

- Add SOCKS proxy support to httpx dependency ([#32](https://github.com/MadSkittles/Router-Maestro/pull/32))
  - Changed `httpx` to `httpx[socks]` to include the `socksio` package, fixing CLI failures when a SOCKS proxy is configured via `ALL_PROXY` environment variable

### Documentation

- Add `tool_choice` finish_reason behavior analysis and diagnostic script ([#31](https://github.com/MadSkittles/Router-Maestro/pull/31))
- Enforce branch check before making changes in CLAUDE.md

---

## v0.1.20 (2026-03-09)

### Bug Fixes

- Fix Gemini tool call translation — non-streaming args + streaming premature emit ([#30](https://github.com/MadSkittles/Router-Maestro/pull/30))

---

## v0.1.19 (2026-03-09)

### Features

- Add Gemini-compatible API routes ([#26](https://github.com/MadSkittles/Router-Maestro/pull/26))
- Add tool calling support to OpenAI-compatible endpoint
- Add Gemini CLI config command with model selection

### Bug Fixes

- Merge tool_calls from all Copilot response choices (fixes multi-choice handling)
- Use multiarch builder for multi-platform Docker builds
- Rename gemini-cli to gemini, strip provider prefix from model
- Ruff format fixes for Gemini route files

### Documentation & Tests

- Expand CLAUDE.md with full project structure and key concepts
- Update README with Gemini support
- Add auth and tool parameter tests

---

## v0.1.18 (2026-03-06)

### Bug Fixes

- Recover tool calls from XML content when provider misplaces them ([#28](https://github.com/MadSkittles/Router-Maestro/pull/28))
  - GitHub Copilot API sometimes returns `finish_reason="tool_calls"` but embeds tool calls as `<tool_call>` XML in `message.content` instead of the proper `message.tool_calls` field
  - Add shared recovery utility (`tool_parsing.py`) that detects and extracts structured tool calls from XML content
  - Integrate into `CopilotProvider` and `OpenAIChatProvider` non-streaming paths
  - Add debug logging in Anthropic route for production diagnosis

---

## v0.1.17 (2026-03-06)

### Bug Fixes

- Fix 500 error when Anthropic API requests include `tools` parameter ([#27](https://github.com/MadSkittles/Router-Maestro/pull/27))
  - Add `tool_calls` field to `ChatResponse` and allow `content` to be `None`
  - Forward `tools`/`tool_choice` in OpenAI base and Anthropic native provider payloads
  - Convert OpenAI-format `tool_calls` back to Anthropic `tool_use` blocks in both streaming and non-streaming responses
  - Fix JSON string arguments not being parsed in `translate_openai_to_anthropic`

### Documentation

- Rename `RELEASE_NOTES.md` to `CHANGELOG.md`

---

## v0.1.16 (2026-03-05)

### Features

- Auto-route to 1m model variant when `context-1m` beta header is detected ([#25](https://github.com/MadSkittles/Router-Maestro/pull/25))
  - Claude CLI sends `anthropic-beta: context-1m-*` when user selects `[1m]` model variant
  - Automatically rewrites model ID to the `-1m` variant (e.g. `claude-opus-4-6` → `claude-opus-4.6-1m`) when available in provider cache
  - Add `find_extended_context_variant()` utility with normalized matching for dot/hyphen differences

---

## v0.1.15 (2026-03-02)

### Bug Fixes

- Use fresh httpx client for CopilotProvider non-streaming operations, resolving admin endpoint hangs under concurrent streaming load ([#23](https://github.com/MadSkittles/Router-Maestro/pull/23))

### Refactoring

- Migrate to `StrEnum` instead of `(str, Enum)` pattern for cleaner enum definitions

### Documentation

- Add API translation layer documentation with detailed translation paths and message handling

---

## v0.1.14 (2026-02-13)

### Features

- Add thinking passthrough and model metadata for Opus 4.6 ([#22](https://github.com/MadSkittles/Router-Maestro/pull/22))
- Add token counting cache, model overrides, streaming accumulation, and thinking budget config
- Add `docker-compose.dev.yml` for local source builds
- Centralize httpx timeout handling with shared constants ([#20](https://github.com/MadSkittles/Router-Maestro/pull/20))

### Bug Fixes

- Enable HTTP/2 and optimize connection pool for Copilot provider ([#18](https://github.com/MadSkittles/Router-Maestro/pull/18))
- Add SSE keepalive heartbeats to prevent silent streaming timeouts
- Use fine-grained httpx timeout for Copilot HTTP client ([#17](https://github.com/MadSkittles/Router-Maestro/pull/17))
- Increase Copilot timeout to 600s and improve stream error logging ([#16](https://github.com/MadSkittles/Router-Maestro/pull/16))
- Address code review findings from refactoring

### Refactoring

- Extract TTLCache utility to deduplicate cache patterns ([#19](https://github.com/MadSkittles/Router-Maestro/pull/19))
- Consolidate HTTP error handling in providers
- Remove dead code and legacy aliases from tokens module
- Extract block field helpers to simplify `translation.py`
- Extract message close helper in responses streaming
- Deduplicate CLI config commands
- Simplify `tool_result` content parsing in translation
- Simplify streaming code and deduplicate SSE error handling

---

## v0.1.13 (2026-02-11)

### Features

- Add fuzzy model ID matching with `rapidfuzz` ([#15](https://github.com/MadSkittles/Router-Maestro/pull/15))
- Add provider-aware token counting configuration ([#11](https://github.com/MadSkittles/Router-Maestro/pull/11))

### Bug Fixes

- Expand `AnthropicThinkingConfig` type to include `adaptive` and `disabled` variants

### Documentation

- Document fuzzy model ID matching in README
- Embed quick start demo video in README

---

## v0.1.12 (2026-02-07)

### Features

- Align token counting with VS Code Copilot Chat for accurate estimation ([#10](https://github.com/MadSkittles/Router-Maestro/pull/10))
- Sort non-priority models in `list_models` by provider, family, and version ([#9](https://github.com/MadSkittles/Router-Maestro/pull/9))

### Refactoring

- Replace character-based token estimation with tiktoken ([#6](https://github.com/MadSkittles/Router-Maestro/pull/6))
- Support dict inputs in token counting functions ([#8](https://github.com/MadSkittles/Router-Maestro/pull/8))

### CI

- Ensure releases only happen from master branch

---

## v0.1.11 (2026-02-05)

### Features

- Integrate tiktoken for accurate token counting ([#5](https://github.com/MadSkittles/Router-Maestro/pull/5))
- Add model-specific token calibration from agent-maestro

### Bug Fixes

- Improve token estimation accuracy with centralized function ([#3](https://github.com/MadSkittles/Router-Maestro/pull/3))

### Documentation

- Add GitHub MCP tools preference to CLAUDE.md

---

## v0.1.10 (2026-02-05)

### Bug Fixes

- Handle `tool_use` and `tool_result` blocks in token counting ([#2](https://github.com/MadSkittles/Router-Maestro/pull/2))

---

## v0.1.9 (2026-02-04)

### Bug Fixes

- Handle `tool_reference` content blocks in Anthropic API
- Merge env config instead of replacing to preserve user variables ([#1](https://github.com/MadSkittles/Router-Maestro/pull/1))

### Refactoring

- Extract shared OpenAI-compatible chat logic into base class
- Move inline imports to module level and improve test coverage

---

## v0.1.8 (2026-02-03)

### Bug Fixes

- Prevent duplicate tool call emissions in Responses API streaming

### Documentation

- Add version update instructions to CLAUDE.md

---

## v0.1.7 (2026-02-03)

### Features

- Add OpenAI Responses API support for Codex models

### Bug Fixes

- Use `isinstance` for type narrowing in credential check

### Documentation

- Add Codex CLI configuration to README

---

## v0.1.6 (2026-02-02)

### Features

- Add Anthropic-compatible `/api/anthropic/v1/models` endpoint
- Add test model to Anthropic Messages API
- Add GitHub Actions CI and release workflows

### Bug Fixes

- Fix config command to preserve existing settings
- Fix Pylance type warnings in Anthropic routes
- Fix lint errors in tests: remove unused imports, sort imports

---

## v0.1.5 (2026-02-02)

_Note: v0.1.5 changes were included as part of the v0.1.6 tag._

### Features

- Add GitHub Actions CI and release workflows
- Add interactive config command

### Bug Fixes

- Preserve existing settings in config command
- Fix lint and type errors

---

## v0.1.4 (2026-01-29)

### Features

- Add Docker quick start guide
- Document contexts concept for remote VPS Docker deployments
- Add interactive config command

### Bug Fixes

- Fix streaming type error and improve markdown formatting
- Fix Docker run command to match `docker-compose.yml`
- Fix markdown lint issues in README

---

## v0.1.3 (2026-01-29)

### Breaking Changes

- Remove stats tracking feature

---

## v0.1.2 (2026-01-29)

_Initial public release._

### Features

- Multi-provider routing with priority-based model selection
- OpenAI-compatible and Anthropic-compatible API endpoints
- GitHub Copilot, OpenAI, Anthropic, and custom provider support
- Typer-based CLI with subcommands: `server`, `auth`, `model`, `context`, `config`
- Docker support with multi-arch builds
- Config hot-reload for live configuration updates
- Fallback CLI commands for improved routing documentation
- Context-aware server status
- Comprehensive VPS deployment and Claude Code integration docs

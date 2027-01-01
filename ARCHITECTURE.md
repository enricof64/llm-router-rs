# vram-router — Architecture v4

> v4.1 adds §19 (streaming, a first-class requirement for chat, TTS and STT). v4 = v3 + independent review fixes folded **into the body**. The body is normative; §17 is only a rationale log. Implementation order: Phase 2 supports `stop/start` only.

Single-binary, OpenAI-compatible router + GPU model lifecycle manager.
Replaces `llama-swap` (process lifecycle) and `LiteLLM` (aliases, routing) on a
2-GPU Linux home server. Rust, `tokio` + `axum`.

Status: **design v2 (decisions of 2026-12-22 applied)**. Nothing below is implemented yet except config types.

Goal: llama-swap **and** LiteLLM are removed entirely. The router takes LiteLLM's listen address
(same port, same `/v1/*` surface, same alias names), so no client is reconfigured; a thin
proxy on the old address is the fallback if some client cannot move.

---

## 1. Resource tiers

Every backend belongs to exactly one tier. The tier decides who may evict it.

| Tier | Meaning | Examples | Evictable? |
|---|---|---|---|
| `gpu_resident` | Must stay on GPU. Has a fixed `reserved_vram_mib` per GPU. | whisper.cpp (STT), Chatterbox (TTS), embedder, reranker | Never, unless an LLM sets `allow_evict_resident = true` |
| `always_on_cpu` | 0 VRAM, started at boot, restarted on crash. | OCR on CPU, CPU fallbacks | Never |
| `gpu_exclusive` | Heavy LLM. Competes for the VRAM left after residents. **At most one is `Hot` at a time.** | capy-flash, basalt, llama-server | Yes, by the scheduler |
| `remote` | External OpenAI-compatible API. No local resources. | OpenRouter | n/a |

### VRAM budget

```
pool(gpu_i) = total(gpu_i) - Σ reserved_vram_mib(resident on gpu_i) - safety_margin_mib
```

- The **reservation is a floor, not the truth**. Before any start/load the
  scheduler reads real free VRAM from the `HardwareMonitor` and requires
  `free(gpu_i) >= model.min_free_mib[i]`; the estimate alone is never trusted
  (other containers also use the GPUs).
- Engines that grab all free VRAM (basalt, capy-flash) are told how much to
  leave: the router injects `{vram_reserve_mib}` (= residents + margin) into the
  model's `args`/`env` templates. This is the router's main job for residents:
  it makes "never starve whisper/chatterbox" structural, not a per-model flag
  someone forgets.
- **Engine support differs (from the engines' own help and typical wrapper scripts):**
  basalt has `--vram-reserve-mib` and otherwise takes all free VRAM → reserve is
  enforced by the engine. capy-flash (`ninfer-serve`) has no *resident-reserve* flag (`--vram-headroom-mib` only sizes the KV pool with `--kv-capacity auto`); its
  protection is `--load-min-free-mib auto|N` (+ `--load-wait-seconds`), which makes
  a load answer 503 instead of failing mid-load. So for capy-flash, residents are
  protected only by the router's own NVML check plus that 503, and `depends_on`
  ensures residents are Ready (and holding their VRAM) *before* the LLM sizes itself.
  Today's wrapper scripts do the same by polling `nvidia-smi` and waiting on
  whisper/chatterbox `/health`; the router replaces those shell loops.
- Host RAM is a second budget (`MemAvailable`, read from `/proc/meminfo` on
  every decision, never cached longer than 1 s). See §5.

---

## 2. Backend state machine

```
                 start()                    health ok
   Stopped ───────────────► Starting ─────────────────► Hot ◄──────────┐
      ▲                        │ fail/timeout            │ │           │
      │                        ▼                         │ │ load()/   │ restore()
      │                     Failed ──(backoff)──► Stopped│ │ restore   │
      │                                                  │ ▼           │
      │            stop() finished       Draining ◄──────┘ (admission closed,
      │                 ▲                   │              in_flight → 0)
      │                 │                   │ in_flight == 0
      │              Stopping ◄─────────────┤
      │                 ▲                   ├──────────► Unloaded       (process alive, VRAM freed:
      │                 │                   │  unload()                  capy-flash /unload)
      └─────────────────┘                   └──────────► Checkpointed   (process alive, VRAM+KV in host RAM:
                                               checkpoint()             cuda-checkpoint)
   Unloaded ──load()──► Hot        Checkpointed ──restore()──► Hot
   Unloaded / Checkpointed ──stop()──► Stopping ──► Stopped
```

Additions to the states you listed (flagged for review):

- **`Draining`**: a sub-state of "leaving Hot". Admission is closed (new requests
  wait), existing SSE/audio streams finish. Without it, "never unload with a
  stream in flight" has no place to live.
- **`Failed`**: start/health timeout or crash. Backoff, then `Stopped`. Surfaced
  in `/admin/status`. A `Failed` backend never blocks the pool.

Tier-specific shape:

| Tier | States actually used |
|---|---|
| `gpu_resident`, `always_on_cpu` | `Stopped → Starting → Hot`, and `Failed`; stopped only at shutdown |
| `gpu_exclusive` | all of them |
| `remote` | permanently `Hot` (health = last-call success; circuit breaker, not a process) |

### Transition table

| From | Event | To | Driver call | Precondition |
|---|---|---|---|---|
| Stopped | ensure_hot | Starting | `start` | pool lock held; VRAM + RAM checks pass |
| Starting | `Health::Ready` | Hot | `health` poll | **Ready is the engine's own readiness, never bare HTTP 200**: basalt answers 200 while still loading, so models declare `ready_json = {loaded=true}` and the poll matches the body; capy-flash `/health` reports Engine state |
| Starting | timeout / exit | Failed | `stop` (kill group) | — |
| Hot | evict | Draining | — | pool lock held; target ≠ self |
| Draining | in_flight == 0 | Unloaded / Checkpointed / Stopping | `unload` / `checkpoint` / `stop` | drain timeout not exceeded |
| Draining | drain timeout | Hot (abort swap) | — | swap request gets 503 `swap_timeout` |
| Unloaded | ensure_hot | Hot | `load` | VRAM check (capy-flash itself answers 503 if short) |
| Checkpointed | ensure_hot | Hot | `restore` | RAM was reserved at checkpoint time |
| any local | shutdown | Stopping → Stopped | `stop` | in-flight drained or timeout |

**Park strategy** (what "evict" means) is chosen per model, `park = "unload" | "sleep" | "checkpoint" | "stop"`,
and falls back down that list when a precondition fails (e.g. checkpoint → stop when
`MemAvailable` is too low).

---

## 3. Locking invariants

Three levels, always acquired in this order. Never the reverse, never skip.

1. **`pool_lock`** — one `tokio::sync::Mutex<PoolState>` for the whole
   `gpu_exclusive` pool. Held for the entire duration of a swap
   (drain → park old → start/load new → health ok). Only the holder may change
   the state of any `gpu_exclusive` backend, and only the holder may start a
   `gpu_resident` backend's VRAM-affecting restart.
2. **`backend.state`** — per-backend `Mutex<BackendState>`; held only for
   state reads/transitions, **never across a driver `.await`** (the transition
   is recorded as `Starting/Draining/...` first, lock released, driver called,
   lock re-taken to commit).
3. **`backend.in_flight`** — `AtomicUsize` + `Notify`. Lock-free; touched by
   every request.

Invariants (each one has a test in Phase 2):

- **I1 Single hot LLM.** At any instant `|{b : tier=gpu_exclusive ∧ state ∈ {Starting, Hot, Draining}}| ≤ 1`, except while the
  holder of `pool_lock` is mid-swap (old = Draining, new not yet Starting).
- **I2 No unload under load.** `unload/checkpoint/stop` on a backend is only
  issued when `state = Draining ∧ in_flight == 0`. SSE streams and audio
  requests hold an `InFlightGuard` for the whole body lifetime (guard is moved
  into the response body stream, dropped on completion **or** client
  disconnect).
- **I3 Admission race closed.** A request obtains its guard *under* the
  `backend.state` lock after checking `state == Hot`
  (`try_admit() -> Admit`, `enum Admit { Admitted(InFlightGuard), NotHot, SlotsFull }`; slot reservation `in_flight < max_concurrency` is part of the same critical section). Drain sets `Draining`
  under the same lock, so a request either gets in before the drain (and is
  waited for) or sees `Draining` and waits for the swap. No window between
  "check hot" and "count in-flight".
- **I4 Singleflight.** Swaps are scheduler-owned `Transaction{id, generation, plan, phase}`; waiters subscribe to
  `watch<(generation, Result)>` (§17.1). `NotHot` → re-resolve and (maybe) join/start a transaction; `SlotsFull` never
  enters the swap path: ride aliases wait on a per-backend `Notify` up to `queue_timeout_ms`, then `fallback_remote` or 503.
  N concurrent requests needing the same target await one shared result; a
  request needing a *different* target is queued (§6) and re-evaluates after
  the swap, because the alias resolver may now pick the model that just became
  hot (affinity/active → zero swap).
- **I5 Residents are untouchable.** `Scheduler::plan_swap` has no code path
  that returns a `gpu_resident` eviction unless the *incoming* model has
  `allow_evict_resident = true`. When it does, the plan lists the residents it
  will stop; they are restarted (not just left down) when that LLM leaves.
- **I6 RAM guard.** Applies to **every state that retains host RAM**: `Unloaded` (capy-flash keeps page-locked weights unless
  `--unload-release-host`), `Sleeping`, `Checkpointed`. Effective budget = `min(MemAvailable, cgroup_headroom)` where
  `cgroup_headroom = memory.max - memory.current` of the router container (pinned memory counts and is not swappable).
  Parking requires `budget ≥ retained_size_estimate + ram_safety_margin`, where the estimate is `host_ram_mib`, or, when the model sets
  `park_extra_ram_mib`, only that additional RAM (an engine that stays resident while parked, e.g. `engine_sleep`, already has its
  awake footprint out of the live budget, so counting `host_ram_mib` again would double-count and make every park fall back to stop).
  A Sleeping/parked model still really holds its RSS, which the live budget reflects, so other models' start decisions see it. Starting a model that does not fit the budget
  (`host_ram_mib + ram_safety_margin_mib`) first stops/evicts retained backends (oldest first) until it fits, whatever its size
  (`ram_evict_threshold_mib` no longer gates this). Waking a `Sleeping` backend needs no host RAM check (it already holds its RSS);
  if a wake fails before the engine is touched, the backend is stopped and cold-started instead of staying `Sleeping`. The container memory cap
  is set from the RAM census, never copied from another launcher's cap.
- **I7 Zero orphans.** Every child is spawned in its own process group
  (`setsid`); `stop` is `SIGTERM` to the group → grace → `SIGKILL` to the group.
  Shutdown and `Failed` both go through the same path. On startup the router
  scans for stale PID files of its previous run and kills those groups.
- **I9 Dependencies are healthy before the target starts.** In a start transaction every `depends_on` entry that is not
  `suppressed` is started when it is not Hot, then **waited for**: `RuntimeDriver::health()` is polled every 250 ms until it
  reports Ready (a parked `Sleeping`/`Unloaded` engine counts as satisfied: it holds no VRAM and wakes on demand), up to
  `dependency_ready_timeout_s` (model field, else `scheduler.dependency_ready_timeout_s`, default 180). On timeout the
  transaction fails with `dependency X not healthy after N s`, the target is never started and evicted residents are restored
  by the same error path as any other failure. This is what lets an engine that takes all free VRAM at launch start only
  after the embedder, reranker and speech engines hold their memory. Probes are plain driver calls bounded by their own HTTP
  timeout (`health_timeout_s`): the wait takes no lock besides the `pool_lock` the transaction already owns, ends at its
  deadline or on shutdown, and is dropped with the (scheduler-owned) transaction. A `remote` dependency without `health_path`
  has no probe and is Ready at once. The wait is recorded as a `dependency_wait` event (target, dependency, waited ms, ok)
  only when a wait really happened, and `/admin/status` shows `waiting_for: "waiting for <dep>"` on the target meanwhile.
- **I8 Lock-order safety.** No code holds `backend.state` while waiting for
  `pool_lock`. Request path: `resolve → (maybe swap under pool_lock) → try_admit`.

---

## 4. Drivers (`RuntimeDriver`)

```rust
#[async_trait]
pub trait RuntimeDriver: Send + Sync {
    async fn start(&self)      -> Result<()>;   // spawn / ensure process, wait for readiness
    async fn stop(&self)       -> Result<()>;   // group-wide terminate
    async fn unload(&self)     -> Result<()>;   // free VRAM, keep process (default: Unsupported)
    async fn load(&self)       -> Result<()>;   // inverse of unload     (default: Unsupported)
    async fn checkpoint(&self) -> Result<()>;   // park VRAM in host RAM (default: Unsupported)
    async fn restore(&self)    -> Result<()>;   // inverse               (default: Unsupported)
    async fn health(&self)     -> Health;       // Ready | Loading | Unloaded | Down(reason)
    fn endpoint(&self)         -> Endpoint;     // base URL + optional auth header
    fn capabilities(&self)     -> DriverCaps;   // which of unload/checkpoint are real
}
```

`capabilities()` lets the scheduler pick a park strategy without try/fail.

| Driver | Backs | Notes |
|---|---|---|
| `ProcessDriver` | whisper.cpp, chatterbox, basalt, llama-server, embedder, reranker | process group, env incl. `CUDA_VISIBLE_DEVICES`, log forwarding to `tracing`, readiness poll, restart-on-crash only for `always_on_cpu`/`gpu_resident` |
| `CapyFlashDriver` | capy-flash | wraps a `ProcessDriver`. `unload` → `POST /unload` (409 while a request runs → treated as drain not finished, retry), `load` → `POST /load` (503 = not enough VRAM → surfaces as a planning error). Same model file → `unload/load`; different model file → `stop/start`. Reserves a `switch()` hook for a future `POST /switch`. Uses `/health` state to distinguish `Unloaded` from `Down`. |
| `CudaCheckpointDriver` | wrapper over any `ProcessDriver` | shells out to `cuda-checkpoint --toggle --pid`. `checkpoint`/`restore` only. **The binary may be missing** — driver reports `capabilities().checkpoint = false` when it is missing, and the config validator rejects `park = "checkpoint"` then. Engines with multi-process/NCCL (tp2) may not be checkpointable at all: per-model opt-in, default off. |
| `ContainerDriver` | residents in other containers | talks to `vram-router-helper` over a Unix socket (§16.1); readiness/health via the engine's own HTTP health |
| `RemoteHttpDriver` | OpenRouter, any OpenAI-compatible | `Hot` always; key from env var (`api_key_env`), never from the file; circuit breaker so `spillover` can skip a dead remote. |

---

## 5. Hardware monitor

```rust
pub trait HardwareMonitor: Send + Sync {
    fn gpus(&self) -> Result<Vec<GpuStats>>;   // index, uuid, total/used/free MiB
    fn mem_available_mib(&self) -> Result<u64>; // /proc/meminfo MemAvailable
}
```

- `NvmlMonitor` (feature `nvml`, Linux): `nvml-wrapper` + `/proc/meminfo`.
- `MockMonitor`: scriptable values, used by every test and on non-GPU dev machines.
- Pass UUIDs straight into `CUDA_VISIBLE_DEVICES=GPU-aaa,GPU-bbb`; inside the child the engines see **relative indices 0,1 in the order listed**, so `--devices 0,1` args must follow that order.
- GPUs addressed by **UUID** in config (index order can change between boots),
  resolved to indices at startup.

---

## 6. Alias resolver and request path

Strategies (config `[aliases.*]`, `strategy = ...`):

| Strategy | Resolution |
|---|---|
| `active` | the currently Hot `gpu_exclusive` LLM; none hot → `fallback` (boots it) |
| `affinity` | any `candidates` member that is Hot (or Unloaded/Checkpointed before a cold one); else `preferred` |
| `pinned` | exactly `target` |
| `spillover` | `primary`, unless `estimated_input_tokens > overflow_context_tokens` or `primary` is `Failed` → `overflow_target`; staying on `primary`, `overflow_target` is its fallback and an interactive request not served by the primary within `queue_timeout_ms` (ready wait) moves there |

- A target may be a model **or another alias** (depth ≤ 2, cycle check at load).
- Token estimate for spillover: `ceil(bytes_of_message_text / 3.5)`; cheap and
  deliberately conservative. It is a routing hint, not a tokenizer.
- Per alias: `defaults` (merged into the body **only for keys the client did not
  set**), `rewrite_model = <upstream id>`.
- `GET /v1/models` lists aliases + models. Response headers:
  `X-Resolved-Model`, `X-Swap-Duration-Ms` (0 when zero-swap).

**Request path** (chat/completions/embeddings/rerank/audio):

```
auth → parse the JSON body with serde_json::Value (cost is negligible next to TTFT; no custom partial parser
       until a benchmark proves a problem) → resolve alias → rewrite `model`, merge defaults/profile
     → ensure_hot(target, priority) → try_admit() → proxy upstream (stream body, guard moved into the stream) → response headers
```

Multipart (`/v1/audio/transcriptions`): the `model` field is read from the first
part only while streaming; the body is forwarded untouched when the alias maps
to a model with the same upstream name, otherwise the single field is
rewritten in-stream.
**Retry/fallback vs streaming (explicit rule):** an endpoint that has `fallbacks` or retry (e.g. `whisper-1`) buffers the request body in
memory up to `max_retryable_body_bytes` (default 25 MiB); within that size a failure *before any response byte* replays the same body on
the next backend. Above the threshold the body is streamed straight through and **no mid-upload retry/fallback** is attempted (error
returned). `/v1/responses` must support SSE streaming as well as non-streaming.

### Ride aliases per engine (verified)

- capy-flash: `--no-thinking`, `--default-reasoning-effort`, per-request effort. basalt: `--reasoning-effort {none,…}` as server
  default and per-request "effort, thinking switch or budget". **The exact per-request key must be verified per engine** (spike); profiles in the example are placeholders.
- A model that spends most of its tokens thinking: `rideable = false` by default; becomes true only if the spike shows a fast
  no-think answer. A `ride` alias then falls through to the next rideable hot model, else to `fallback` (never a swap).

### Priority lanes

- `X-Priority: interactive` (default) | `background`.
- Two explicit queues per pool (not mutex FIFO); interactive always dequeued first.
- **Background never causes a swap while interactive traffic is active**
  (`interactive_in_flight > 0` or interactive queue non-empty). It waits, or
  routes to a backend that is already Hot (zero-swap is always allowed); after
  `background_max_wait_s` it gets `503 + Retry-After`.
- **Background never evicts interactive in-flight work**, by I2.
- No promotion: a background request that waited past `background_max_wait_s` is **rejected** (503 + `Retry-After`).

### Idle TTL

Optional `ttl_idle_s` per `gpu_exclusive` model: after N idle seconds, park
(per `park`) to free VRAM, so a later whisper/TTS burst has headroom. `0` =
never. Idle = no admission and no completed request for `ttl_idle_s`; the housekeeping task (`scheduler.housekeeping_ms`, default 1000) checks it.
Requests admitted through a `ride` alias do not refresh the clock (admission or completion) unless the model sets `ride_refreshes_ttl = true`, see §11.
The home model is never parked by TTL. Only `stop` is implemented so far. The TTL also applies to non-exclusive, non-`autostart`, non-remote models
(on-demand helpers such as a CPU fallback engine; see "Audio pipeline").

---

## 7. Shutdown

`SIGINT/SIGTERM` → stop accepting → `Draining` all backends → wait for
in-flight up to `shutdown_drain_s` → `stop()` every driver in parallel
(group kill) → exit 0. A second signal skips the drain.
Inside the scheduler `shutdown()` sets the shutting-down flag first (every transaction, crash restart and housekeeping action re-checks it
under the pool and refuses to start anything), joins housekeeping and the spawned transactions / crash handlers within
`shutdown_drain_s` (aborting what is left), drains, then stops every backend under the pool (bounded wait; stops anyway on timeout).

---

## 8. Replacing llama-swap and LiteLLM: feature mapping

| Feature (llama-swap / LiteLLM) | vram-router |
|---|---|
| On-demand load by model name, idle `ttl` | ✅ `ttl_idle_s` (park strategies arrive in Phase 3) |
| `groups` (`swap` / `exclusive` / `persistent`) | ✅ tiers + pool lock; `exclusive` ≈ model flag `evict_all` |
| `useModelName`, `aliases`, `unlisted` | ✅ `upstream_model`, aliases, `listed = false` |
| Startup preload | ✅ `autostart` + `restore_order` (residents first, each waits for real readiness) |
| Readiness check | ✅ health path + optional `ready_json` (some engines answer HTTP 200 while still loading) |
| Engine stderr capture | ✅ built in (forwarded to `tracing`) |
| `/running`, `/api/models/unload/<m>`, `/upstream/<m>/*` used by scripts | ✅ compat listener (`compat_listen`, auth configurable) |
| Warm-model watchdog | ✅ built in (§12) and crash supervision |
| Non-LLM engines (image generation, OCR) | ✅ ordinary `ProcessDriver` models with `capabilities` |
| Model aliases with per-alias default parameters / template kwargs | ✅ alias `defaults`, per-model `profiles` |
| GPU → CPU embedding fallback | ✅ `cpu_fallback` and alias `fallbacks` |
| Request-body fix-up callbacks | ✅ `gateway/guards.rs` (`/v1/responses` input-item normalization) |
| Virtual keys, admin UI for keys | ❌ out of scope by decision: static bearer keys (plaintext from env or sha256) with per-key allowed aliases (plus a runtime overlay of the allowed list, see "API models") |
| Remote models registered at runtime (`/model/new`), per-deployment budgets and spend, access groups | ✅ "API models and the management API" (LiteLLM-compatible subset) |
| Provider format translation (Anthropic, …) | ❌ not built in: backends must speak the OpenAI API; Gemini/Mistral/OpenRouter/OpenAI are used through their OpenAI-compatible endpoints; `anthropic/` is a hook that answers 501 until a translator is merged |

**Prompt-cache trap (documented, enforced by a validator warning):** changing a template kwarg such as `reasoning_effort` between aliases that share one
backend changes the prompt prefix and invalidates the engine's cached tool schemas. Fallbacks must not point at "same backend, different effort".

`litellm-import` converts a LiteLLM `config.yaml` into aliases and remote models; its output is deployment-specific and must stay out of version control.

## API models and the management API

API models are remote (cloud) deployments registered **at runtime** by a client application, replacing the part of LiteLLM that such an app uses to add paid/BYOK models. They live beside the config models and are never part of `config.toml`.

**Management API** (main listener, LiteLLM-shaped bodies and errors `{"error":{"message","type","param","code"}}`, authorized by an **admin key**: a `[[server.api_keys]]` entry with `admin = true`; every other key is inference-only and gets 403, a missing/unknown key 401):

| Endpoint | Behaviour |
|---|---|
| `POST /model/new` | `{model_name, litellm_params:{model:"<provider>/<upstream>", api_key, api_base?, max_budget?, budget_duration?, input_cost_per_token, output_cost_per_token, cache_read_input_token_cost?, cache_creation_input_token_cost?}, model_info:{id?, access_groups?, ...custom}}`. Returns the redacted deployment. **Duplicate `model_info.id` = 409** (no silent replace; use PATCH). A `model_name` equal to a config alias/model = 409 (config always wins at routing). Missing id is generated. Unknown provider, bad numbers, `os.environ/` key references and other secret-looking params = 400 |
| `POST /model/delete` `{id}` | 200 / 404 |
| `PATCH /model/{id}/update` | partial: `litellm_params` keys are set (null removes; `api_key` rotates), `model_info` keys are set (null removes, `access_groups` replaces, `id` cannot change), `model_name` may change. Spend, in-flight reservations and the budget window carry over (the revision shares the old one's ledger). A changed `api_base` or provider is subject to the `api_base` policy below |
| `GET /model/info` (also `/v1/model/info`, `?litellm_model_id=`) | `{data:[{model_name, litellm_params (api_key = "***redacted***"), model_info:{id, access_groups, provider, spend, spend_total, max_budget, budget_reset_at, last_error, ...custom fields as stored}}]}` |
| `GET /key/info` | any valid key: `{info:{key_alias, key_name, models: <effective allowed list>, admin}}` for the **caller's own** key |
| `POST /key/update` `{key, models}` | admin: replaces that key's allowed list (aliases, model names, access groups, `*`). `key` is the plaintext of a configured key (matched like at authentication); unknown key 404; **an empty list is refused (400)**, it must never mean "all". Stored as an overlay keyed by sha256, persisted, and applied at authorize time |

Provider by `litellm_params.model` prefix: `openai/`, `openrouter/`, `mistral/`, `gemini/` are OpenAI-compatible HTTP APIs (default bases `https://api.openai.com/v1`, `https://openrouter.ai/api/v1`, `https://api.mistral.ai/v1`, `https://generativelanguage.googleapis.com/v1beta/openai`, overridable by `api_base`); the request is the client's body with `model` rewritten to the upstream id and `Authorization: Bearer <key>`; the response `model` is rewritten to the deployment's `model_name`. The upstream id may contain slashes and so may `model_name`. `anthropic/` deployments are translated by `providers::anthropic` and sent to `<api_base or https://api.anthropic.com>/v1/messages` (`x-api-key`, `anthropic-version`) for `/v1/chat/completions` only: request `to_request_with`, response `from_response` (model = the deployment's `model_name`), streams through `StreamTranslator` (always with usage so spend is known; the usage chunk is stripped unless the client asked), errors `translate_error` (529 -> 503). Spend uses the translated `usage` (`map_usage`: cache reads/creations priced with the deployment's cache prices). Thinking is selected per deployment with `model_info.anthropic_thinking` = `budget` (default), `adaptive` or `off`; **newer Claude models reject `budget` and need `adaptive`**.

**Store** (`server.state_dir`, default `<config dir>/state`, file `api-models.sqlite`, dir 0700 / file 0600): SQLite (`rusqlite`, bundled) with deployments, key overlays and the spend ledger. API keys are encrypted with XChaCha20-Poly1305 under a key derived from the master secret (`SHA-256("vram-router/api-models/v1" || secret)`), random 192-bit nonce per value, deployment id as associated data. The secret comes from the env var named by `server.secret_key_env`; it is **required** once an admin key exists or the store file exists. A canary value proves the secret on open: a wrong secret fails with a clear message. Without it the management endpoints answer 503 `management_unavailable` and `main` refuses to start when an admin key is configured. Keys are never logged, never returned and never written to the audit log. The derivation is a single SHA-256, adequate for a random high-entropy secret, **not** for a human password. Rotating the secret is not supported (re-create the deployments).

**Resolution and isolation.** In `json_route`, a model name that is not a config alias/model is looked up among the deployments before the resolver runs; several deployments may share a `model_name` (first one the key may use and whose budget is not exhausted wins; no retry on another deployment after a request was sent). API models are always Hot, take **no pool lock**, no activity guard and no slot, never trigger a swap/start/stop, and do not count as interactive activity for background gating. They apply to `/v1/chat/completions`, `/completions`, `/responses`, `/embeddings`, `/rerank` (JSON routes); audio/WebSocket routes only know config models. They are not listed in `/v1/models`.

**Authorization.** A key may use a deployment when its allowed list (the `/key/update` overlay if present, else the file's `allowed_aliases`) contains the `model_name`, `*`, or any of the deployment's `access_groups`. Config alias semantics are unchanged. The overlay lives in the `Config` snapshot (`KeyOverlay`, shared cell) and a reload hands it to the new snapshot.

**Budgets and spend.** `max_budget` (USD) with optional `budget_duration` (`30d`, `24h`, `90m`, `45s`, `1mo`=30 d): the window starts at creation (a PATCH keeps it) and, when elapsed, restarts at the first request after it (spend of the window back to 0); without a duration the budget is for the lifetime of the deployment. Cost = tokens from `usage` x configured per-token prices; `prompt_tokens`/`input_tokens` are assumed to **include** cached tokens, cache reads (`prompt_tokens_details.cached_tokens` / `cache_read_input_tokens`) and creations (`cache_creation_input_tokens`) are billed at their own price when configured and then removed from the ordinary input count. For streams on `/chat/completions` and `/completions` the router adds `stream_options.include_usage=true` when the client did not ask, and removes the extra usage chunk (or the `usage` field of a final content chunk) from what the client sees. When the window spend is `>= max_budget` a request is refused **before** calling the provider with 400 `{"error":{"message":"Budget has been exceeded! ...","type":"budget_exceeded","code":"400"}}`. Admission reserves an estimate (see "Spend accounting" below), so concurrent requests cannot all pass on the same remaining budget; a request whose provider reports no usage is charged an estimate, not nothing. Spend is kept in memory and flushed to SQLite every 5 s and on shutdown (a crash loses at most that window). `vram_router_api_spend_usd{model}` is exported; `model_info` carries `spend` (window), `spend_total`, `budget_reset_at`, `last_error` (status line only, e.g. `HTTP 401`).

**Spend accounting (§20 backlog, done).** The spend of a deployment lives in a *ledger* (`Arc<Mutex<DepState>>`, table `spend` keyed by deployment id) separate from the editable record (`models` table), so editing never touches spend.
- *Reservation.* Admission (`Dep::reserve`, one critical section) reserves `input_tokens x input_price + output_cap x output_price`: input tokens = request body bytes / 3 (cautious), output cap = `max_tokens` / `max_completion_tokens` / `max_output_tokens` of the request, else 4096 (so without a client cap the reservation is a heuristic, not a bound), clamped to 1 M. A request is admitted when nothing is in flight and the recorded spend is below `max_budget` (a lone request may still overshoot by its own cost) or when `spend + reserved + estimate <= max_budget`. The reservation is released and the real cost charged in one critical section when the request ends.
- *Settlement.* Refused request, connection error/timeout before response headers, provider error status: released, nothing charged. 2xx with `usage`: real usage. 2xx without usage (client left mid-stream, stream error/idle timeout/oversized line, EOF without a usage frame, unparsable or unreadable body): input estimate + generated characters / 3 (content, reasoning, tool calls; capped by the output cap), so tokens the provider already billed are never lost. A header timeout is not charged (the provider may or may not have billed).
- *Edits and deletes.* `PATCH` builds the new revision around the same ledger; in-flight requests of the old revision charge the shared ledger. The `models` write no longer carries spend. `DELETE` keeps the ledger as a tombstone (`deleted_ms`) and the in-memory ledger stays flushable until no request references it; adding the same `model_info.id` again within `SPEND_RETENTION_MS` (366 days, the longest budget window) restores the history (window start, window spend, total), after which the row is purged. A create without `model_info.id` reuses the id of the single deleted deployment of that name (ambiguous or none: a new random id and a fresh ledger). Re-registering under a *different explicit id* starts from zero.
- *`api_base` policy* (`src/apimodels/policy.rs`, applied by `/model/new` and `/model/{id}/update`, not when stored rows load at startup): refused: user information, query string/fragment, link-local/unspecified/multicast addresses and the cloud metadata name, always. Any origin other than the provider's default one (loopback, private, another host, plain http) needs `litellm_params.allow_custom_api_base = true`. On PATCH, changing the origin to a non-default one while keeping the stored key needs a new `api_key` or the confirmation repeated in the same request; changing the provider needs a new `api_key`. **Breaking for clients that registered a custom `api_base` without the field** (new registrations and edits only; stored deployments keep working). **Resolution (final pass):** at create/update the hostname is resolved (3 s timeout; a failed lookup does not reject) and every address is judged like a literal one: link-local/unspecified/multicast/metadata (including `fd00:ec2::254`) always refused, loopback/private/CGNAT/unique-local only with `allow_custom_api_base = true`. The API-model HTTP client (`AppState::api_http`) uses a resolver (`policy::GuardedResolver`) that applies the same filter on every new connection, which narrows DNS rebinding: a name that later answers a never-allowed address cannot be connected to, and a private one only when a deployment of that host carries the confirmation. Remaining window: connections already open (keep-alive) are not re-resolved, IP literals are checked statically only, and stored rows that predate the check now fail at connect time if their name resolves to a private address without the confirmation.

**Admin UI/API.** `#/api-models` lists deployments (provider, upstream, budget used/limit, window reset, access groups, last error) with delete; `GET /admin/api/api-models`, `DELETE /admin/api/api-models/{id}` on the admin listener. Creating/updating is the management API above. Create/update/delete and `/key/update` are audit-logged (`api_model_create|update|delete`, `key_update`) with the admin key's name as actor and names only.

## 9. Out of scope (v1)

- Spend tracking / budgets / virtual-key management (dropped on purpose).
- Model download or conversion.
- Cross-request batching (engines do their own).
- Multi-host.
- Engine-specific tuning flags: they live in the model's `args`; the router only injects VRAM/RAM numbers, ports and model ids.

---

## 10. Design decisions

| # | Decision |
|---|---|
| D1 | llama-swap and LiteLLM are both replaced; the router takes LiteLLM's address/port. No budgets, no spend tracking. |
| D2 | Embedder and reranker are `gpu_resident`; they are evicted only by a model with `allow_evict_resident`, and restored before the home model. CPU fallbacks (`cpu_fallback`) are part of v1. STT: whisper.cpp on GPU is the main backend, a CPU service the fallback. |
| D3 | A very large model may use `evict_all`; the router (not an external watchdog) restores residents, then the home model. |
| D4 | `unload` / `sleep` / `checkpoint` are enabled per model only after a measured spike (§17.3 rationale); Phase 2 supports `stop/start` only. |
| D5 | The watchdog is built in: `home_model` + `restore_order` (§12). |
| D6 | Image generation and OCR run through the router; a small compat surface keeps llama-swap-style scripts working (§15). |
| D7 | Engine selection (which inference engine serves which model) is outside this repository. |

## 11. Parallel-aware "ride the hot model" aliases

Use case: daily driver = Qwen4-35B; Mistral is loaded for a coding session; the phone keyboard
(`local-tastiera`) asks for a quick correction. It must **not** swap back to Qwen4: it should run on
whatever is hot, with thinking off, in a free parallel slot.

- Alias strategy `active` gains `mode = "ride"`: pick the hot `gpu_exclusive` chat model that has a free slot
  (`max_concurrency - in_flight > 0`); if none is hot, boot `fallback`; if the hot model is full, wait up to
  `queue_timeout_ms` then use `fallback_remote` or fail (never swap for a `ride` alias, even interactive).
- `defaults` can be a **named profile resolved per backend**: `defaults_profile = "nothink"`; each model declares
  `[models.X.profiles.nothink] = { chat_template_kwargs = { enable_thinking = false } }` (key differs per engine/template).
  A profile missing on the chosen backend is a config error at load time, not a runtime surprise.
- Cache-trap guard (§8): profiles that change `reasoning_effort`/template kwargs shift the prompt prefix; the validator
  warns when a `ride` alias and a long-session alias would share a backend with different kwargs only if both are
  declared `cache_sensitive = true` (agent/tool sessions).
- Slots count: `max_concurrency` per model comes from config (qwen4: 3, mistral: 2, 27b: 1); a 1-slot model is not
  rideable by default.

### 11.1 Following a guest model (vision, TTL, identification)

A `ride` alias used as "follow whatever is loaded" (the guest is whatever a long session loaded; everyone else keeps
being served by it instead of swapping the normal driver back in) has three extra rules.

- **Vision-aware ride.** A model that can see lists `"vision"` in `capabilities`. A request with image input (chat
  `image_url` part, Responses `input_image` part; `resolver::has_image`) only rides a hot rideable model with that
  capability (the one with a free slot first). If none qualifies the request leaves the ride lane: it resolves to the
  alias' `vision_target` (default `fallback`) as a **normal, swapping** request (`Resolved::ride = false`, profile of that
  target). Requests without images keep riding. `vision_target` must be a model with `vision` and the alias' profile;
  `vision_target`/`swap_wait_ms` need `mode = "ride"` (validated).
- **Bounded swap wait (`swap_wait_ms`).** Only for such a redirected request. The swap never evicts in-flight work (I2),
  so it first drains the guest. `swap_wait_ms` caps that drain for the transaction the request creates (a request that joins
  a running transaction gets its result): when it expires with work still in flight the swap is abandoned, the guest goes
  back to Hot and keeps serving, and the client gets `503 backend_busy` with `Retry-After: 10` and a message naming the
  busy model. It bounds the drain only, not the start of the new model. **Relation to `scheduler.drain_timeout_s`: the
  shorter one wins**; both end in the same `backend_busy` 503 (any swap whose victims do not drain in time now gets it,
  not only image requests). Streams see it as the usual error event because headers are already out.
- **TTL neutrality.** A request admitted through a ride alias (`Resolved::ride`, not edge requests) touches neither at
  admission nor at completion the idle-TTL clock of the model it rides; direct (non-ride) admissions and a start do. While
  it is in flight the model is not idle (in-flight > 0 blocks parking). So ride-only traffic cannot keep a guest alive
  beyond `ttl_idle_s` after its last direct use; a guest whose last direct request is older than the TTL is parked right
  after the last in-flight ride request finishes. Model switch `ride_refreshes_ttl = true` restores the old behaviour.
- **Identification.** Every successful response of a chat/completions/responses request (streaming or not; audio and
  WebSocket upgrades too) carries `X-Resolved-Model` and `X-Router-Model`, both the backend that served it; the body is
  not rewritten. They are stripped on the public edge like `X-Resolved-Model`. A streaming request that had to wait
  (keep-alive path) carries the headers of the primary chosen at resolution time.
- **Full guest.** When the ridden guest has no free slot the request waits the ride wait (`queue_timeout_ms` of the
  largest `spillover` alias, default 5 s), then gets `503 slots_full` with `Retry-After: 5` and the model name.

## 12. Home model and watchdog (built in)

- `home_model` and `restore_order = ["embedder", "reranker", "stt", "tts", "<home_model>"]`.
- When the pool becomes empty (idle TTL, an `evict_all` model leaving, a crash), the scheduler restores in `restore_order`, each step waiting for
  **real readiness** (`ready_json`, not just HTTP 200) before the next, so the home model never sizes itself before residents hold their VRAM.
- Each restore step also waits for real health: after an evicted resident is restarted it must report Ready before the next step,
  and a `remote` model listed in `restore_order` with a `health_path` is waited for (its probe, up to `dependency_ready_timeout_s`)
  at its place in the order, so the home model never sizes itself before an external embedder is back (I9). A step that times out
  is logged and the restore continues.
- Park strategies per model: `unload` (engine endpoint), `checkpoint` (cuda-checkpoint), `sleep` (engine-native), `stop`. Anything but `stop`
  requires a host-RAM check (I6) and a measured spike. Cold start time is dominated by the engine itself; the router's gains are zero-swap alias
  routing, parked wake-ups where RAM allows, and no shell-script polling.

### Hang detection (alert only)

An engine process can be alive and still stop answering. Every `scheduler.health_probe_interval_s` (default 15, `0` = off) the
watchdog (`scheduler/hang.rs`) probes each **Hot local** backend with `driver.health()`; `scheduler.health_probe_failures` (default 3)
consecutive failures (`Down` or a probe timeout; `Loading`/`Unloaded`/`Sleeping` count as answering) flag the backend `unhealthy`:
`unhealthy: true` in `/admin/status`, one `unhealthy` event (ok=false) per episode, gauge `vram_router_backend_unhealthy{model}` = 1.
The first good probe clears it (event ok=true, gauge 0). **The router never restarts or stops a backend because of this**: it is an
alert. Probes run concurrently, each bounded by `health_timeout_s + 1`, never touch the pool lock, are skipped while test mode is on
or the router shuts down and for any backend that is not Hot (a transition ends the previous verdict), and a verdict is discarded if
the backend changed generation (epoch) while the probe ran.

### Test mode (hold the pool)

For benchmarking or debugging other engines on the same GPUs, an in-memory flag on the scheduler (`scheduler/test_mode.rs`) makes the router
**passive**: it never starts, swaps, loads, restores or unparks a model on its own.

- Gate: `ensure_hot` (the single path of every start/swap/unpark) returns `SchedError::TestMode` for any backend that is not already Hot. The gateway
  answers 503, error type `test_mode`, `Retry-After: 30`; candidates and fallbacks that are Hot (remote backends, resident helpers) still serve. Streaming
  requests skip the keep-alive path (which exists to wait for a start) and get the plain pre-stream 503. In-flight requests are untouched.
- Housekeeping returns right after `sync_sleeping`: no idle parking, no restore of residents or of `home_model`. Crash supervision marks the backend
  Failed and reports it, but does not restart it unless `scheduler.test_mode_restart_crashed = true`.
- Operator actions are exempt: `POST /admin/api/models/{name}/start|stop` and the rest of the admin API work (start uses an `operator` flag on the same path).
- Always expires: `ttl_s` (default `scheduler.test_mode_default_ttl_s` = 14400, hard max 86400, 0 rejected). Expiry is lazy (every check compares the deadline)
  and eager (a timer logs the `expired` event once). Not persisted: a restart turns it off.
- **Turning it off (or expiry) reloads nothing by itself.** The normal watchdog restores residents and the home model on its next housekeeping tick.
- API `GET/POST /admin/api/test-mode {on, ttl_s?, reason?}` (actor from `x-admin-actor`); `test_mode: {on, since_ms, expires_ms, reason, actor}` in
  `/admin/status` and `/admin/api/status`; events of kind `test_mode` (`on`/`off`/`expired`), audit action `test_mode`, gauge `vram_router_test_mode`;
  UI: "TEST MODE" status-bar chip and a card on the Maintenance page. CLI: `vram-router ctl ... test-mode on|off|status` (`src/ctl.rs`).

## 13. Out of scope: engine benchmarking

Comparing inference engines is a separate activity; the router only needs each engine's launch command, health path and readiness rule.

## 14. Remaining open items

1. Exact alias list and kwargs migration from LiteLLM (generated, reviewed once).
2. Which clients, if any, cannot follow the address change (proxy fallback).
3. `/v1/responses` for engines that do speak `/responses` natively: plain passthrough plus input-item normalization; chat-only engines are translated (`api = "chat_only"`, §20).

---

## 15. Drop-in compatibility

To replace LiteLLM without touching clients the router: listens on LiteLLM's internal port and publishes the same host ports; carries the same
network aliases; accepts the existing virtual keys by **sha256 of the key** (`key_sha256`) with their allowed-alias lists; and serves llama-swap-style
routes on `compat_listen`. Only OpenAI-compatible backends are supported. Key import is verified on a copy of the key store before cutover.

**Keyless internal clients.** With `compat_auth = "none"` every request on the compat listener is marked trusted-internal (a request
extension set by a compat middleware, turned into an internal header after any client-sent copy is stripped; never settable from the main
listener). `authorize` then lets a request *without a bearer token* use LOCAL config aliases and models only (nothing that can reach a remote model). API-model deployments, the
management routes (`/model/*`, `/key/*`) and the admin API still need a valid key even on the compat port; a presented key is validated
normally; `compat_auth = "bearer"` is unchanged. `/upstream/{m}/*` is GET/HEAD only, first path segment `slots|props|metrics|health|stats`
or `v1/models`, everything else 403 (also any `%`, backslash or dot segment in the path); remote models are never proxied raw.
The rerank endpoint is served as `/rerank`, `/reranking`, `/v1/rerank`, `/v1/reranking` on both listeners.

**Gateway policy.** `server.request_timeout_s` (900): total timeout of non-streaming proxied requests. `server.upstream_header_timeout_s` (300):
request sent -> response headers, for JSON, SSE, buffered audio and the compat passthrough (streamed uploads are exempt: the clock would
include the client's upload time); both answer 504 `upstream_timeout` and release the slot (a fallback candidate is tried first).
`server.default_max_tokens` (32768, 0 = off): injected after alias defaults/overrides for chat/completions of config models only.
`GET /model/info` (admin key) lists API deployments first, then every alias and listed model as `{model_name, litellm_params:{model:<upstream>},
model_info:{...}}` using the optional `model_info` table of the alias/model. A non-loopback `admin_listen` without a non-empty
`admin_token_env` value refuses to start unless `server.allow_open_admin = true` (unsafe). With no `api_keys` the router logs a WARN at startup
(gateway OPEN), `auth_enabled` is in `/admin/status`, and API-model deployments are refused (401) because they need a key.
Rewriting buffers at most 8 MiB of JSON / 1 MiB per SSE line, above which bytes pass through unchanged.

## 16. Deployment

- One container with the NVIDIA runtime on all GPUs, the models mount, `ulimit -l unlimited` (page-locked memory) and `init: true` (zombie reaping).
- Memory limit sized from a host-RAM census: it must cover the largest engine plus its pinned memory (I6 uses `min(MemAvailable, cgroup headroom)`).
- A `remote` model may describe a service managed elsewhere (another container, another host): `health_path` (+ `ready_json`,
  `health_timeout_s`) makes it a gated dependency (§3 I9). The probe URL is `base_url` without its trailing `/v1` plus `health_path`,
  sent with the model's `api_key_env` bearer when set. Without `health_path` there is no probe (always Ready, as before).
- Residents that live in separate containers need a start/stop path: a restricted host-side helper on a Unix socket (`start|stop|status` for named
  containers). The Docker socket is not mounted into the router.

### 16.1 Host helper (`vram-router-helper`) and `driver = "container"`

The helper is a second, tiny binary that runs on the **host** (it needs the docker CLI) and listens on a Unix socket (mode 0660, optional group).
It reads an allow-list (`helper.toml`):

```toml
socket = "/run/vram-router/helper.sock"   # or --socket
socket_group = "vram-router"              # optional; the router container's user must be able to write the socket
token_env = "VRAM_HELPER_TOKEN"           # optional shared secret, sent as `x-helper-token` (in addition to socket permissions)
default_stop_timeout_s = 30
max_stop_timeout_s = 60                   # `?timeout=` is capped here

[containers.speech]                       # alias used by the router
name = "speech-engine"                    # docker container name, validated as [A-Za-z0-9][A-Za-z0-9_.-]*
verbs = ["status", "start", "stop"]       # default: all three
```

Protocol (HTTP/1.1 over the socket): `GET /v1/containers/{alias}` -> `{"alias","status","health"}` (`status` is one of
running/exited/restarting/created/paused/removing/dead/unknown, `health` is healthy/unhealthy/starting or null when the container defines no
healthcheck); `POST /v1/containers/{alias}/start`; `POST /v1/containers/{alias}/stop[?timeout=N]`. Start and stop are idempotent and answer
with the new status. Unknown alias, unknown path or a verb not allowed for that alias is a plain 404. There is no way to pass docker arguments:
the helper only runs `docker start <name>`, `docker stop -t N <name>`, `docker inspect --format ... <name>` through `std::process::Command` with fixed
argument arrays (no shell), and every action is logged.

Router side: a model with `driver = "container"` needs `container` (the alias), `base_url` (engine `/v1` URL as seen from the router), and a helper
socket (`helper_socket` on the model or `server.helper_socket`; `server.helper_token_env` names the env var with the secret). `start` = `POST start`
then wait until the engine's own `health_path`/`ready_json` says Ready (failing early if the container dies); `stop` = `POST stop`; `health` =
container status + HTTP probe; crash supervision polls the container status, so a resident in another container is restarted/evicted/restored
exactly like a local process.

Deployment: run the helper as a service and mount only the socket into the router container.

```ini
# /etc/systemd/system/vram-router-helper.service
[Unit]
Description=vram-router host helper
After=docker.service
[Service]
Environment=VRAM_HELPER_TOKEN=change-me
ExecStart=/usr/local/bin/vram-router-helper --config /etc/vram-router/helper.toml
User=root
Restart=on-failure
RuntimeDirectory=vram-router
[Install]
WantedBy=multi-user.target
```

The helper creates the socket in a private 0700 staging directory beside it and renames it into place, so it is never reachable with a wider mode than 0660; it shuts down gracefully on SIGTERM/Ctrl-C and removes the socket file.

Without systemd: `VRAM_HELPER_TOKEN=change-me nohup vram-router-helper -c /etc/vram-router/helper.toml -s /run/vram-router/helper.sock &`.
Mount `-v /run/vram-router/helper.sock:/run/vram-router/helper.sock` (the single socket file, not the directory with the Docker socket) into the router
container. Whoever can write the socket can start/stop the allow-listed containers and nothing else; the helper itself runs with docker access, so
keep the allow-list minimal.

## 17. Rationale (review outcomes already reflected in the body)

- 17.1 Scheduler-owned transactions (never owned by an HTTP handler); subscribers get a terminal `(generation, Result)`; dependencies are resolved inside the
  transaction; exit events arrive on an independent channel; every driver call has a deadline; admission reserves a slot atomically; failures restore residents.
- 17.2 **Hardening pass (code review of scheduler + drivers).** A queued transaction revalidates under the pool before any lifecycle
  action (shutdown, test mode unless operator, suppressed resident, removed model) so state checked before queuing cannot be stale;
  shutdown sets its flag first, joins the scheduler-owned tasks with `shutdown_drain_s`, then stops everything under the pool;
  crash cleanup runs under the pool on the driver/epoch observed at the crash (the backend is `Stopping` meanwhile, `Failed` only
  after); every wait that holds or waits for the pool is bounded (pool acquisition: `2 x swap_ready_timeout_s`, joiners: pool wait + drain + VRAM wait + the target's, its dependencies' and the residents' own start/health timeouts, both `pool_busy`; `ProcessDriver::stop`:
  10 s after SIGKILL); a `stop()` that errors or cannot be confirmed never records `Stopped`: the backend becomes `Failed` with
  `stop_unconfirmed` and stays a swap victim, so nothing is launched over an engine that may still hold VRAM; `ProcessDriver` keeps
  the process-group id separately from the `Child`, so a leader reaped by `try_wait` cannot orphan its GPU workers; a removed
  backend refuses admission (`try_admit`); the dependency deadline starts before the first probe and bounds each probe.
- 17.3 Engine claims (unload cost, sleep RAM, cuda-checkpoint with multi-GPU/pinned memory) are unproven until measured: gate each per model.
- 17.4 A Docker socket with an application allow-list is not a security boundary; use a minimal host helper.
- 17.5 Operational controls from day one: metrics, correlated ids, readiness reasons, bounded queues, backpressure, upstream cancellation on disconnect,
  authenticated admin/compat routes, atomic validated config reload, failure injection in mock drivers.
- 17.6 Public edge: a proxy-set `X-Edge: public` header restricts a request to `public = true` keys and closes admin/management routes (§20, "Public edge keys"). It is a restriction the proxy adds, not a credential; the router must not be reachable by clients except through that proxy.

## 18. Management UI (full, served by the binary)

Goal: manage models, rules and runtime from one place, no SSH/TOML editing for routine changes. Served on the admin listener
(`/ui`, static assets embedded in the binary, no build step on the server; talks to `/admin/api/*`, the same API a CLI can use).

**Pages**
(Layout since the UI polish pass: see the redesign paragraph in §20; the page list below is the feature inventory.)
1. **Dashboard** — per-GPU VRAM bars (used/reserved/free), host RAM and cgroup headroom, every backend with state, in-flight count,
   queue depth by lane, last swap duration, active transaction with its phase; fallback-in-use badges (e.g. STT on fallback).
2. **Models** — list/detail per model: tier, driver, command/args/env, ports, VRAM/RAM numbers, slots, profiles, ready check, park strategy,
   TTL. Actions: Load / Unload / Sleep / Checkpoint / Stop / Restart, "make home model", "pin hot". Create/clone/edit/delete with
   validation (same validator as startup) and a diff before apply. Live log tail (stdout/stderr per backend, kept on disk).
3. **Aliases & rules** — table of aliases with strategy (`active`/`ride`/`affinity`/`pinned`/`spillover`), targets, fallbacks, default
   params and profiles; a **"test route" box**: pick alias + priority + token estimate → shows resolved backend, whether it would swap, and why
   (dry-run of the resolver). Spillover thresholds, queue timeouts, priority rules, restore order, home model, residents' eviction policy.
4. **Keys & clients** — API keys (hash only), allowed aliases, per-key rate limits; last-seen per key. (No budgets by decision.)
5. **Traffic** — recent requests (alias → resolved model, priority, queue wait, swap ms, TTFT, tok/s, status), filters, per-alias stats, errors.
6. **Operations** — swap history with phase timings, failure/crash log, config history with one-click rollback, "drain & maintenance mode",
   engine spikes (run a load/unload/checkpoint self-test on a model and record the result that unlocks the strategy, §17.3).
7. **Benchmarks (later)** — run the 1v1 protocol from the UI, store results, compare engines per model.

**Config model**: `config.toml` stays the source of truth (git-friendly); the UI edits it through the API: validate → show diff →
atomic write with timestamped backup → **hot reload** (immutable in-flight snapshots, §17.5). Secrets never shown or stored in the file
(env references only). Every change is an audit-log entry (who, what, diff). A bad edit can never take the router down: reload failure
keeps the previous config and reports the error in the UI.

**Hot-reload semantics on running backends:** reload applies immediately to aliases, keys, policy and *future* starts. A backend that is already
running (or a `gpu_resident`) whose `args/env/limits` changed is marked `config_stale = true` in `/admin/status` and the UI — never
killed silently mid-session — and picks up the new config at its next swap or an explicit restart.

**Auth/safety**: admin listener loopback by default; when exposed it requires a separate admin credential (not the API keys), CSRF-safe
(token header, same-origin), destructive actions (stop, delete, evict-all) need confirmation and are refused while an interactive stream
is in flight unless forced. UI is a thin client over the admin API — everything it does is also scriptable.

**Phasing**: Phase 3 ships Dashboard + Models (read/actions) + test-route (covers most operational value). **Status: UI v1 done** (`src/admin/`: `/ui` single embedded HTML page, no build step, no external assets; `/admin/api/{status,aliases,models/{name}/start|stop,route-test}`; optional `server.admin_token_env` bearer auth on the API, the static `/ui` shell stays loadable so the page can take the token). Not yet: the editor, keys, traffic, operations pages and the model actions beyond start/stop (sleep/checkpoint/restart, log tail). Phase 4 (config editor, audit log, traffic history, keys UI) starts only after 1–2 weeks of real production use, so the UI is not rewritten while the `config.toml` schema settles; benchmarks last. The admin API and state/metrics it needs are designed in Phase 2 so the UI is not a retrofit.

---

## 19. Streaming (first-class requirement: models, TTS, STT)

Principle: **responses are never buffered; the first byte from the engine is the first byte to the client.** Only the *request* side may be
buffered (bounded, §6 `max_retryable_body_bytes`) so fallback can replay it.

| Path | Streaming behaviour |
|---|---|
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (`stream:true`) | SSE passthrough chunk-for-chunk, including `usage` chunk (`stream_options`) and `[DONE]`; no re-framing unless a profile rewrite requires it. Engines' reasoning deltas pass through untouched |
| `/v1/audio/speech` (TTS) | chunked response forwarded as produced (wav/pcm/mp3/opus); `Content-Type` and `Transfer-Encoding` preserved; nothing waits for the full clip. Time-to-first-audio-byte is a tracked metric |
| `/v1/audio/transcriptions` (STT) | upload streamed/buffered per §6; `stream=true` (SSE transcript events) passed through when the backend supports it, otherwise plain JSON. Backends differ — see "to verify" below |
| WebSocket (live voice, realtime-style STT/TTS) | transparent bidirectional proxy on a dedicated route, one `InFlightGuard` for the whole session, ping/pong keep-alive, close frames propagated both ways |
| `/v1/embeddings`, `/v1/rerank` | not streamed (request/response) |

Rules (each has a test in Phase 2 against a mock engine that emits slow chunks):
1. **No buffering/compression** on streaming responses (no gzip layer, `X-Accel-Buffering: no`, flush per chunk).
2. **Backpressure:** bounded channel between upstream and client; a slow client slows the upstream read, never grows memory unbounded. Per-connection byte cap.
3. **Timeouts are per phase, not total:** connect, time-to-first-byte, and **idle-between-chunks** (e.g. 60 s) for streams; the 900 s total timeout applies to non-streaming only. Long thinking streams stay alive.
4. **Keep-alive:** SSE comment frames (`: keepalive`) sent while a swap/queue wait is in progress so clients and proxies do not time out during the ~20 s a cold swap takes; the response status/headers are sent only when the backend is Hot (queue errors still map to a clean 503 before any byte).
5. **Disconnect = cancellation:** client drop closes the upstream connection immediately (engines that keep generating after a dropped connection are listed in the engine notes); the `InFlightGuard` is released only when the stream body is dropped, so drain (I2) waits for real completion.
6. **Failure mid-stream:** fallback/retry only **before the first response byte** (§17.2). After the first byte: SSE gets a terminal `data: {"error": ...}` event then close; audio/WebSocket get a clean close with an error code. Never silently splice two backends' output.
7. **Priority and streams:** a stream already running keeps its slot; a swap waits for it (drain timeout §3) — streaming never starves or is killed by a background swap.
8. **Metrics per stream:** TTFB, inter-chunk max gap, bytes, tokens/s (when `usage` is present), cancellation count, fallback-before-first-byte count; shown in the UI Traffic/Dashboard pages.
9. **Ride aliases and streaming:** `ride` admission (slot) happens before headers; a `SlotsFull` wait emits keep-alives per rule 4.

**To verify in the Phase-2 engine spike (not assumed):**
- Does whisper.cpp's server stream transcripts (SSE or chunked) or only return full JSON? If not, a router-side option is "segment and stream": split with VAD and emit partial results as SSE — decide only if the engine cannot do it.
- Does chatterbox stream audio chunks for `/v1/audio/speech` (and in which formats), and what is its time-to-first-audio?
- Does the fallback service stream in the same format, so a TTS/STT fallback before first byte is transparent to the client?
- Which engines stop generating when the client disconnects.

---

## Audio pipeline (§19.1)

Goal: the gateway can replace a separate speech proxy that sits in front of STT/TTS engines. Everything is generic and config-driven;
engine names below (`stt-main`, `stt-fallback`, `tts-main`, `tts-fallback`) are placeholders. Code: `src/gateway/audio/`. The candidate loop
(`run_candidates`) serves `/v1/audio/speech` (JSON) and buffered `/v1/audio/transcriptions`; the streaming-upload path (`upload.rs`) shares
the field edits, timeouts and headers. Rule §17.2/§19.6 is unchanged: fallback only before the first byte reached the client.

**Paths are resolved against the engine origin** — the endpoint `base_url` without its trailing `/v1`. This applies to `form_tts.path`
and `warmup.path` (so a warm-up of `/v1/audio/speech` and a form engine at `/tts` both work).

| Feature | Config | Behaviour |
|---|---|---|
| First-byte budget | model `first_byte_timeout_ms` | the budget covers response headers **and** the first body chunk, so it works for streaming audio and JSON alike. On expiry the upstream request is dropped (the engine sees a disconnect) and the next candidate is tried; the client has not received a byte. 5xx before the first byte also falls to the next candidate |
| Sticky engine | `sticky_s`, `sticky_first_byte_ms`, `retry_503_once_when_sticky` | the last 2xx answer per `(alias, engine)` is tracked (`AudioState`). While an engine answered within `sticky_s`, its budget becomes `sticky_first_byte_ms` and one 503 is retried on the same engine, so the next piece of a reply keeps the voice. If it still fails, the request falls back (a failed request is better than none) |
| Forced / appended fields | alias `overrides`, `appends` | order: client -> `defaults` (missing keys only) -> `overrides` (replace) -> `appends` (concatenate to a string value; a single space joins two non-empty strings; a missing value becomes the append text; non-string values are left alone). Applies to JSON bodies and multipart form fields (buffered and streaming-upload paths). `model` cannot be overridden (validated) |
| STT field edits, streaming path | same | for uploads above `max_retryable_body_bytes` the router reads the plain fields up to the first file part (still bounded by 64 KiB), rewrites/inserts them and fixes `Content-Length`. Fields sent **after** the file part pass through untouched |
| Normalization | model `audio_normalize = "wav16k_mono"`, `audio_normalize_optional`; `server.ffmpeg_bin`, `ffmpeg_timeout_s`, `ffmpeg_max_output_bytes` | buffered STT only: `ffmpeg -nostdin -i pipe:0 -ac 1 -ar 16000 -f wav pipe:1`, stdin/stdout written and read concurrently, hard timeout, output cap, killed on drop; the WAV header sizes are made truthful. One run serves every candidate that asks for it. Missing binary -> `500 normalize_unavailable` (candidate fails, the next one may answer) unless `audio_normalize_optional` (original audio passes through); failed conversion -> `400 normalize_failed`. **Not applied** to streamed uploads (the file is never held) |
| Duration | model `request_timeout_base_s`, `request_timeout_per_audio_s`, `fallback_max_audio_s` | seconds = normalized WAV data / 32 000 B/s; otherwise the exact value from a WAV header; otherwise `bytes / 16 000` (a 128 kbit/s heuristic, for streamed uploads the Content-Length). Wait for the answer = `base + per_audio * seconds` (headers + first chunk; the smaller of it and `first_byte_timeout_ms` when both are set). A **fallback** candidate (index > 0) with `fallback_max_audio_s` is skipped, without being started, for longer audio; if the main engine then fails the client gets `503 audio_too_long_for_fallback` naming the limit |
| On-demand helpers | model `ttl_idle_s` on a non-exclusive model that is not `autostart` (not remote) | `ensure_hot` starts it on first use; housekeeping stops it after `ttl_idle_s` idle seconds. "Idle" is `last_activity` (touched on `ensure_hot` entry, admission and completion); never stopped while a request holds an in-flight slot or a transaction is pending (`try_begin_park` re-checks under the state lock). The home model and `autostart` models are exempt. Works for `process` and `container` drivers |
| Form-TTS adapter | model `api = "form_tts"`, `[models.x.form_tts]` | `/v1/audio/speech` JSON (`input`, `voice`, `speed`) becomes a form POST (`urlencoded` or `multipart`) with `text_field`, `voice_field` (and optional `speed_field`, constant `extra_fields`). `voices` maps a voice name to a file served by the assets route (`<server.public_base_url>/assets/<file>`) or to an absolute URL; unmapped names use `default_voice`, else are sent as given. The engine's audio streams back unbuffered; `content_type` is advertised when the engine sends none or `application/octet-stream` |
| Assets route | `server.assets_dir`, `server.public_base_url` | `GET /assets/{file}` on the public listener, read-only, flat directory. The name must be a single plain segment (no `/`, `\`, NUL, control chars, leading dot) and the canonical path must stay inside the canonical directory (symlinks out are refused). 404 when `assets_dir` is unset. No authentication: it serves only what the operator placed there |
| Warm-up | model `warmup = { path, method, body, timeout_s }` | fired (best effort, bounded by `timeout_s`, failures only logged) each time a start or unpark makes the backend Hot, holding an in-flight slot so a swap or idle stop waits for it. `POST /admin/api/models/{name}/warmup` runs it on demand and returns the engine status. Remote backends are Hot from the start and are not warmed |
| Response headers | model and alias `response_headers` | added to the proxied response (alias first, then the answering model); never replace content headers (`content-*`), hop-by-hop headers, upstream headers or the router's own `x-resolved-model`/`x-swap-duration-ms`/`x-alias`/`x-request-id`. Names and values are validated at load |

Config reload: the new model fields are not launch fields; changing them never marks a running backend `config_stale` and applies to the next request.

Known limits: chat/completions apply JSON `overrides`/`appends` but not the first-byte budget, sticky window or response headers; WebSocket audio does not use any of this except the session headers (see §20 final pass); the request timeout bounds time-to-first-byte, not total transcription time.

---

## 20. Implementation status

**Ops review pass (fix/review-ops-pass; review findings 10, 11, 12, 18, 19; `scheduler/rv3_tests.rs`, `config/warnings.rs`):**
(#10) interactive activity (which holds off background swaps and the home restore) now counts only requests that can reach a `gpu_exclusive` backend (`Scheduler::begin_request_for`, fed by `Resolved::candidate_names`; `ride` requests name none): remote tiers, residents, CPU helpers and unresolvable models do not count. Compat `/upstream` metadata polls and WebSocket sessions use `begin_untracked()`: a session open for hours must not starve the home restore, and its in-flight guard already keeps its model from being swapped out (decision: WebSocket sessions are not counted at all, not per frame). (#11) housekeeping is two independent loops: the fast one (sleep sync, hang probes, idle parking; nothing in it waits for the pool) and the restore one (residents, home model). The resident restore takes and releases the pool around every single resident (`restore_residents_stepwise`), so a slow restore neither starves hang detection / TTL parking nor holds a queued swap off for the whole list. (#12) shutdown order in `main.rs`: stop accepting, drain the serving futures, drop them (live spend meters settle on drop), only then flush the API-models spend store; the final pool wait is bounded by 10 s (stops run anyway), and the removed-model `retire` task is tracked so shutdown aborts it at the deadline. Total: `shutdown_drain_s` + 10 s + driver stop grace (TERM 15 s + KILL confirm 10 s); with the 120 s container `stop_grace_period` keep `shutdown_drain_s` <= 80 (a warning says so). (#18) per-model `engine_health_fail_fast = N` (default 0 = off): hang detection (§12) stays alert-only by default, but with N > 0 the Nth consecutive failed probe while the leader is alive hands the backend to the normal crash path (`on_crash`: admission closes, group stop, `Failed`, resident restart). Needs `health_probe_interval_s` > 0; detection latency is about `N * health_probe_interval_s`, so choose it well below the wrapper's hand-back window. Not for engines whose health endpoint legitimately stalls under load. (#19) `Config::warnings` (also logged at load) now flags: `gpu_exclusive` without `min_free_mib`, `--vram-reserve-mib` hard-coded in `args` instead of `{vram_reserve_mib}`, `CUDA_VISIBLE_DEVICES` pinned by numeric index while `hardware.gpus` knows UUIDs, and a `shutdown_drain_s` too large for a 120 s grace. They appear as `warnings` in `POST /admin/api/config/validate` and in the UI config page; they never block an apply.

**Gateway security pass (fix/review-gateway-security; review findings 3, 5, 6, 13-17; `tests/review_gateway_sec.rs`, `tests/serve_timeouts.rs`, additions to `tests/uied.rs`):**
(#3) a keyless trusted-internal compat client (`compat_auth = "none"`) may use a model or alias only when every model it can reach (target, fallbacks, candidates, overflow, `cpu_fallback`, followed through nested aliases) is non-remote (`gateway/preauth.rs::local_only`); everything else needs a key. `/api/models/unload/{m}` stops `gpu_exclusive` models only (403 for residents, CPU helpers, remote); `/unload` already did. (#5) `server.stream_write_timeout_s` (60, 0 = off): every chunk, keep-alive and error frame sent to an SSE client has a write deadline; a client that stopped reading is dropped and the in-flight/activity guards released. Not covered: non-SSE responses (`GuardedStream`) and audio bodies, which hyper polls only while the socket accepts data. (#6) the public router authenticates from headers before any body is read (`preauth::pre_auth`): with keys configured, no valid key = 401 (the model name is peeked only from a JSON body of at most 64 KiB, for metrics labels); keyless callers (open gateway, trusted compat) are capped at `server.max_unauth_body_bytes` (16 MiB; audio uploads exempt, the handler has its own caps); valid keys keep the large limits. This also covers chunked STT uploads (authenticated before anything is buffered). (#13) structured config edits answer 409 when the file on disk differs from the active text (reload first). (#14) `/upstream/{m}/*` refuses `%`, backslash, NUL and dot segments in the path and never proxies remote models. (#15) the shared HTTP client uses `redirect::Policy::none()`: a 3xx from an engine or provider is returned, never followed. (#16) admin mutating requests with an `Origin` must match `Host` or `server.admin_allowed_origins`; with no admin token `Host` must be an IP, `localhost` or listed (DNS rebinding); `config/apply` and `config/validate` need `Content-Type: application/json` or `application/toml` (415 otherwise; the UI sends `application/toml`). (#17) `src/serve.rs` replaces `axum::serve` with a hyper accept loop that applies `server.header_read_timeout_s` (30) and keeps graceful shutdown. **Not yet:** body-read idle timeouts for slow authenticated uploads, write deadlines for non-SSE responses, an idle timeout for HTTP/2 connections.

**Public edge keys (feat/public-edge-keys; `gateway/edge.rs`, `tests/public_edge.rs`):** `[[server.api_keys]]` gains `public` (bool, default false). The Internet-facing reverse proxy must set `X-Edge: public` on every request it forwards AND strip the client's own copy first (Caddy, inside `reverse_proxy`: `header_up -X-Edge` then `header_up X-Edge public`); internal listeners and clients never send it. The router trusts the header only because it can only make a request *more* restricted: any request carrying `X-Edge` (any value, fail closed) is an edge request, for which (1) only keys with `public = true` authenticate; every other key, admin included, gets 403 `key_not_public` (the key NAME is logged and an `edge_refused` event recorded, never the secret); (2) keyless access and the trusted-internal compat shortcut never count (401, also on the compat listener); (3) the check runs first in `preauth::pre_auth` (all methods, so GET, WebSocket upgrades, uploads and SSE are covered before any body is read) and again in `authorize`/`authorize_groups`, where `*` in a key's list is ignored on the edge (a stale runtime overlay cannot widen it); (4) `/admin`, `/model*`, `/v1/model/*`, `/key*`, `/upstream`, `/api`, `/running`, `/metrics`, `/unload`, `/ui` answer 404 whatever the key (enforced in the outermost `request_id` layer, so also for `/metrics` when `metrics_public = true`), and the admin listener and the llama-swap compat routes answer 404 to any edge request; `/health` stays open; (5) `/v1/models` on the edge needs a key and lists only the names that key may call. Validation: `public = true` with `admin = true` or a `"*"` alias is a config error; `POST /admin/api/keys` and `PUT /admin/api/keys/{name}` accept `public` (absent on PUT = unchanged) and refuse `*`/admin with 422; `POST /key/update` refuses `*` for a public key (400). The flag lives in the config file (the `/key/update` overlay only carries the model list); the UI Keys page shows a "public (Internet)" column and a toggle in the create/edit dialogs. **Not yet / not verified:** the header is only as trustworthy as the proxy in front (a client that reaches the router directly can omit it, so the router must not be reachable except through the proxy for that listener); no per-key rate limit on the edge; the WebSocket success path past the gate was not exercised against a real engine; the UI JavaScript change was not driven in a browser.

Done and tested against mock engines: config validation; `HardwareMonitor` (mock, system+cgroup, NVML feature); `ProcessDriver` (own process group,
group kill, log forwarding, `ready_json`), `RemoteHttpDriver`, `MockDriver`; scheduler (singleflight transactions, `try_admit` with slot reservation,
drain, `evict_all` + ordered restore, failure restore, VRAM polling + RAM checks, background gating, crash supervision with auto-restart of residents);
resolver (active/ride/affinity/pinned/spillover, defaults/profiles, `cpu_fallback`); gateway (streaming JSON proxy, fallback before first byte, buffered
multipart STT up to a threshold, auth by key/hash, `/v1/models`, `/admin/status`); `/v1/responses` guard; `litellm-import`; **management UI v1** (dashboard, model start/stop with confirm, resolver test-route dry run via `Scheduler::plan_preview`, optional admin bearer token). Phase 4 UI: see below.; compat listener
(`src/compat`: `/running`, `/health`, `/api/models/unload/{m}`, `/unload`, streaming `/upstream/{m}/*` that never starts a model; `compat_auth` none|bearer).; built-in watchdog (`scheduler/housekeeping.rs`): idle TTL parking of `gpu_exclusive` models (park by `stop` only; never with in-flight work,
pending waiters or a running transaction; the home model is exempt) and home-model auto-restore (evicted residents in `restore_order` first, then `home_model` as a
background transaction that yields to interactive traffic, exponential backoff `restart_backoff_ms * 2^n` capped at 5 min after a failed start; `shutdown()` stops it).; multipart STT up to a threshold, auth by key/hash, `/v1/models`, `/admin/status`); `/v1/responses` guard; SSE keep-alive during swaps and idle-between-chunks stream timeout (§19 rules 3, 4, 6, 9: `server.keepalive_interval_ms`, `server.stream_idle_timeout_s`, terminal error event after keep-alive started or mid-stream, disconnect drops the upstream and releases the in-flight guard); `litellm-import`.; **metrics and tracing** (`src/metrics`): hand-rolled Prometheus exposition at `GET /metrics` on the admin listener (behind the admin token; on the main listener only with `server.metrics_public = true`), series prefix `vram_router_` (requests, duration, stream TTFB / max chunk gap / bytes, tokens/s from `usage` chunks, cancellations, fallbacks, swap duration/count/failures by reason, crashes/restarts, admission outcomes, keep-alive frames, queue depth per lane, in-flight and one-hot state per backend, VRAM and RAM gauges read from the `HardwareMonitor` at scrape time); `x-request-id` accepted (sane tokens only) or generated, echoed and put in the request tracing span; every scheduler transaction logs a `txn_id` per phase with the requester ids that joined it; in-memory traffic ring (`server.traffic_buffer`, default 500) served as `GET /admin/api/traffic?limit=` (newest first, no prompt/response content). Unknown model names collapse to `alias="unknown"` to bound label cardinality.

**WebSocket proxy** (`gateway/ws.rs`: `GET /v1/realtime`, `/v1/audio/stream`, `?model=`; resolve/acquire/fallback and upstream connect happen before the upgrade is answered; one in-flight + activity guard per session so swaps drain behind it; close frames and errors relayed both ways, `server.ws_idle_timeout_s` idle close on data frames with ping keep-alive; `ws://` and `wss://` upstreams, see the gateway backlog paragraph). **Pure-streaming multipart** (`gateway/upload.rs`): above `max_retryable_body_bytes` (Content-Length, or a chunked body that outgrows it) every plain field up to the first file part is read (capped, see the gateway backlog paragraph; `model` before `file` and exactly once, else 400), the backend is acquired (ride aliases take a slot), and the body streams through with only the `model` value rewritten (plus alias field edits); bounded memory (`peak_buffered_bytes` test hook), capped by `server.max_upload_bytes` (2 GiB), no retry/fallback once the upload started.

**Config hot-reload** (`config/handle.rs`, `config/diff.rs`, `config/files.rs`, `scheduler/reload.rs`, `admin/config_api.rs`): SIGHUP and `POST /admin/api/config/{reload,validate,apply}`, `GET /admin/api/config` (+`/history`), `POST /admin/api/config/rollback/{backup}`. Parse + `Config::validate()` first (any failure keeps the active config and returns the errors); `apply` writes a temp file, fsyncs and renames over the config after copying the old one to `<file>.bak-<ms>` (newest `server.config_backups_keep`, default 20, are kept); rollback is `apply` of a backup's text. Every request/decision takes one `Arc<Config>` snapshot from the shared `ConfigHandle` and keeps it; the resolver is built per request from it. Applies at once: aliases, resolver rules, API keys, policy/timeouts, restore order, home model, profiles, and every future start. A running backend whose launch fields changed (`tier driver upstream_model command args env port gpus reserved_vram_mib min_free_mib host_ram_mib health_path ready_json base_url api_key_env unloaded_json sleeping_json sleep_idle_s checkpoint_bin container helper_socket`, and `server.helper_*` for container models) keeps running untouched — parked backends (Unloaded/Checkpointed/Sleeping) count as running: a stale parked one is never restored or woken with its old process, `activate_backend` stops it and cold-starts it with the new config —, shows `config_stale = true` in `/admin/status` and `/admin/api/status`, and gets a fresh driver built from the new config at its next start; an idle (stopped/failed) backend takes it immediately. New models join the pool before the snapshot swap (autostart only if no model has to leave); removed models are flagged `removed`, get no new traffic, are stopped when idle (non-residents are drained first, residents stop at the first moment nothing uses them) and are never restored or crash-restarted. Settings read only at startup (`server.listen/admin_listen/compat_listen/max_retryable_body_bytes/log_level/admin_token_env/traffic_buffer/metrics_public`, `scheduler.housekeeping_ms`, `hardware.backend`) are listed in `restart_required` (diffed against the boot config) in the reload report and `/admin/status`.

Park strategies (`unload` via capy-flash endpoints, engine-managed `sleep`, `cuda-checkpoint`) are implemented in `scheduler/park.rs` but **unmeasured**: no real engine spike has been run, so every model stays on `stop` until `park_verified = true` is set by hand after one.

**Drop-in parity (done):** responses report the alias the client asked for in `model` (JSON bodies and SSE frames; binary/audio untouched; `gateway/rewrite.rs`), and `Model.listed = false` hides internal models from `/v1/models` (the LiteLLM importer marks the models it generates unlisted).

**Not yet:** host helper and `driver = "container"` are done (§16.1; tested against a fake `docker` script, not a real Docker daemon).

**Metrics gaps closed** (`src/metrics/{mod,daily}.rs`, `src/admin/stats.rs`, `[metrics]` config; tests `tests/metrics_daily.rs` + unit tests): (1) `metrics.per_key_labels` (default off) adds `vram_router_key_requests_total{key,alias,status_class}`, `key_request_duration_seconds{key}` and `key_tokens_total{key,kind}`. The label is the configured key *name* found by the `request_id` middleware and carried to `Metrics::begin` in a task-local; unknown/missing tokens are `none`, never a token or hash; at most 256 distinct names per process, then `other`. Streamed WebSocket sessions are labelled only if the session is begun inside the request task (not verified). (2) Token counters now also read `usage` from non-stream JSON bodies (only bodies whose first byte is `{`; the last 2 KiB are kept so a needle split across chunks still matches; `completion_tokens`/`prompt_tokens` and `output_tokens`/`input_tokens`). `vram_router_tokens_per_second_nonstream{backend}` = completion tokens over backend-attached to last byte (includes prefill, hence its own histogram). TTFT stays stream-only (a non-stream response has no meaningful first token). (3) `vram_router_queue_waiting{model,lane}` and `queue_wait_seconds{model,lane}` count/time requests inside `acquire` (waiting for a slot, start or swap) per model; the lane-level `queue_depth` is unchanged. There is still no separate admission queue object: "waiting" is the time inside `acquire`. (4) Daily aggregates survive restarts: `metrics.persist` (default on when `server.state_dir` is set) keeps `<state_dir>/metrics.sqlite` with rows `(day UTC, dim alias|backend, name)` of sums and counts (requests, 4xx/cancelled/503/504/other-5xx, fallbacks, tokens in/out, TTFT sum+n, swaps, swap time sum, swap failures); the hot path only adds into an in-memory delta map, a task flushes it every `metrics.flush_interval_s` with one transaction on the blocking pool, shutdown flushes once more, retention `metrics.retention_days` (90) prunes on every flush. `GET /admin/api/stats/daily?days=N` (admin auth, newest day first, default 30) flushes then reads, with totals plus `by_alias`/`by_backend`; without persistence it serves the in-memory counters since start (`persisted:false`). The Traffic page shows the last 14 days below the table. **Not yet:** requests rejected before the model is known (bad JSON, missing model) are not traced; per-key daily statistics; the traffic ring itself is still RAM-only (500 entries); a live-engine scrape of the new series (only mock engines were used).

**Dependency health gating** (§3 I9, §12, §16; `scheduler/deps.rs`, `drivers/remote.rs`, `tests/deps.rs`): done and tested against mock engines and a mock HTTP health server (target waits for a slow remote dependency with the event order asserted, timeout path restores residents and never starts the target, remote without `health_path`, `ready_json` body match, suppressed dependency skipped, `restore_order` waits for a remote probe, config validation). New config: `health_timeout_s`, `dependency_ready_timeout_s` (model, optional) and `scheduler.dependency_ready_timeout_s`; `health_path`/`ready_json` now also apply to `remote` models; event kind `dependency_wait`; `waiting_for` in the backend status; swap-failure reason `dependency_unhealthy`. **Not yet:** a UI line for `waiting_for` (API only), no abort of a wait when a *local* dependency crashes mid-wait (it times out), probing the container driver's dependency beyond what its own `health()` does, a live-engine run.
**Scheduler/driver hardening pass (fix/harden-sched; §3, §7, §12, §17.2; `scheduler/harden_tests.rs`, `drivers/process.rs` tests):** done and tested with mock drivers
(failure injection: stop failure, stop gate, unresponsive/slow health) and real processes: process-group kill after the leader was reaped (+ bounded post-SIGKILL
wait, forwarder reaping); transaction revalidation under the pool (suppressed / removed / shutdown / test mode with the `operator` flag); crash cleanup under
the pool on the observed driver and epoch; shutdown ordering and task joining; bounded pool and joiner waits (`pool_busy`); `try_admit` refuses removed backends;
failed stops are never recorded as `Stopped` (`stop_failed`, `stop_unconfirmed` in status, victim stays selectable); dependency deadline; hang detection
(`health_probe_interval_s`, `health_probe_failures`, `unhealthy` in status/events/metrics). **Scheduler hardening pass 5 (feat/scheduler-hardening-5; `scheduler/hard5_tests.rs`), items 7, 9, 10, 11 and the second half of 12 of the same review, all done and tested with mock drivers:**
(#7) one model/driver snapshot per transaction: `run_txn` holds the target (`hold_target`, flag set under the state lock) and applies a stopped target's pending launch
config *before* planning (a parked target with a staged config is stopped first, as `activate_backend` would have done later); while held, `reconcile` only stages
(`pending`) and `start_backend` does not apply pending; when the transaction ends (`TargetHold` drop) the staged config applies as a reload would (policy fields to a running
backend, everything to an idle one), so the next transaction plans with it. (#9) `restore_residents` returns a result: a resident that failed to start or become healthy stays in `evicted`
(retried), the exclusive target does not start over it, a resident that already runs is only waited for (never restarted), the error path does not restore a second time in the same
transaction, and housekeeping retries failed restores with exponential backoff (`restart_backoff_ms`, capped at 300 s). (#10) `check_resources` fails with `Insufficient` when the model
declares `min_free_mib` and the GPU monitor errors or the configured GPU uuid is not in the measurement, or declares `host_ram_mib` and the RAM budget is unreadable; sums are checked.
A `min_free_mib` id with no `[[hardware.gpus]]` entry has no device to look up and is still skipped with a warning; a model with no requirement is never blocked by its monitor.
(#11) ordinary requests are held to `max_concurrency` when it is **explicitly set and non-zero** (`Model::slot_limit`; the field is now an `Option`, `Model::slots()` keeps "unset = 1" for `ride`
and the UI): `acquire_for` waits up to its `slot_wait` for a slot on the Hot backend (503 `slots_full` after it) and a transaction waits for at most `limit` claims. Unset or 0 = no limit
on ordinary requests (as before); warm-up and `compat` metadata calls stay exempt. (#12, second half) a dependency that must hold GPU memory (`gpu_resident`/`gpu_exclusive`) has to report
Ready: a parked one is woken with `activate_backend` (load/restore/wake) instead of `start_backend`; a Sleeping one is woken once with its `warmup` request, and without one the
transaction fails at once with a reason (a sleeping engine cannot be commanded awake); CPU and remote dependencies still count Sleeping/Unloaded as satisfied. **Not tested:** the warm-up wake of a
Sleeping GPU dependency (needs an HTTP engine), a live engine. **Known edges:** a model with an explicit `max_concurrency` shorter than its real engine parallelism now queues; a warm-up request holds a slot while it runs.
Not verified: a live engine (all tests are mock engines or `sh`/`sleep` processes); the pid-recycling guard in
`ProcessDriver::stop` and the 10 s unconfirmed-kill path (needs an uninterruptible process) have no test.
**Second review pass, scheduler part (fix/audit2-scheduler; `scheduler/audit2_tests.rs`):** done and tested with mock drivers. `sync_sleeping` bounds every probe like the others
(`probe_once`) and commits its Hot/Sleeping verdict only under the pool (waits at most 250 ms for it, a pass is skipped while a transaction runs) and in the same generation, so
§3 "only the pool holder changes an exclusive backend's state" holds; a Sleeping engine that woke up on its own is still recorded as Hot even when another exclusive model is
Hot (it really holds VRAM; the next swap drains it) and a warning is logged. Hot reload: `keep_launch_fields` now covers every entry of `LAUNCH_FIELDS` (a running backend keeps
`health_timeout_s`, `unloaded_json`, `sleeping_json`, `sleep_idle_s`, `checkpoint_bin`, `container`, `helper_socket` too), and `{vram_reserve_mib}` is recomputed on every reload and when a
removed resident goes down (removed residents that are stopped no longer count). Shutdown drains all backends side by side under one `shutdown_drain_s` deadline and stops them side by side
(N stuck backends no longer cost N deadlines); `main` keeps the listeners alive while the scheduler drains (stop accepting, finish in-flight requests, then close) instead of dropping them on
the signal. `txn_wait_bound` counts only `gpu_resident` models (the only ones a transaction restores). Not tested: the `main.rs` signal ordering (no test drives the binary's signal path).
**Anthropic adapter (library only, §22):** `src/providers/anthropic.rs` translates OpenAI chat/completions to and from Anthropic's native Messages API (request, response, SSE stream, errors, headers); pure functions, unit and fixture tests, **not wired into the gateway** and never run against the live API.

**Second audit, routing/admin pass (fix/audit2-routing-admin; `tests/audit2_routing_admin.rs`):** done and tested with mock engines. `spillover` keeps its overflow target as a *fallback* of the primary (primary cannot start, 5xx before the first byte) and `queue_timeout_ms` is now per alias: an interactive request that waits longer than that for the primary to become ready moves on to the overflow target (the primary's transaction keeps running); without it the request waits as before. `active.fallback` must be a model (validation; an alias never worked there); alias depth/cycle validation now covers `affinity` candidates/preferred and `pinned.fallbacks`. Admin: key `allowed_aliases` accept API model names and access groups; `route-test` reports maintenance mode (background) and test mode (cold model) as rejects; the GPU bar subtracts only `safety_margin_mib` (new in `/admin/api/status`) instead of `vram_reserve_mib`, which already includes the residents; the drawer shows `waiting_for`, `unhealthy`, `stop_unconfirmed` and the key overlay; the config diff now sees `listed` (not a launch field) and `server.ffmpeg_*`, `assets_dir`, `public_base_url`. Checked and found NOT a bug: `[models.x.env]` as a real TOML table is handled (`toml_edit::Item::into_value` turns tables into inline tables; regression test added).

**Test mode and `ctl`** (§12, `scheduler/test_mode.rs`, `src/ctl.rs`): done and tested against mock engines (cold request -> 503 `test_mode` with no start, Hot/fallback still served, watchdog and crash restart held and resumed, expiry, operator start, admin API + auth + audit + metrics, UI markers, `ctl` end to end in process and as the built binary). Not yet: persistence across restarts (by design), a live-engine run, per-model holds.

**Park strategies** (`src/scheduler/park.rs`, `src/drivers/{capy_flash,cuda_checkpoint}.rs`): done and tested against mock engines / a fake `cuda-checkpoint` script.
- `park_verified` (per model, default false) gates everything: an eviction uses the model's `park` (default `scheduler.default_park`) only when it is true; otherwise `stop`, with a warning when a park was configured. Fallback to `stop` also on: driver lacks the capability, I6 RAM guard (`min(MemAvailable, cgroup headroom) >= host_ram_mib + ram_safety_margin_mib`, or `park_extra_ram_mib + ram_safety_margin_mib` when the model sets `park_extra_ram_mib`, the additional RAM a park needs for a process that stays resident; validated: park != stop, <= 2 * host_ram_mib; tests in `tests/park_sleep_cmd.rs`), driver error, or a busy engine (HTTP 409) still busy after `park_timeout_s` (retried every 50 ms until then).
- `CapyFlashDriver`: `POST /unload` and `/load` (409 -> `Busy`, 503 -> `Insufficient`, other -> `Failed`); `health()` reads `ready_json` / `unloaded_json`. The validator warns when no arg contains `unload-endpoints`.
- Engine-managed sleep: `sleeping_json` (+ `sleep_idle_s`, substituted for `{sleep_idle_s}` in args/env). The housekeeping pass marks an idle Hot backend `Sleeping` when health reports it and back to Hot when it is awake again; a request to a Sleeping backend is admitted normally (it wakes the engine) and the state returns to Hot. `park = "sleep"` on eviction only records what the engine already did when the driver cannot command it (`sleeping_json` only), else stops; with `driver = "engine_sleep"` the router commands it (see below).
- `CudaCheckpointDriver`: `checkpoint_bin` (default `cuda-checkpoint`), every call has a `park_timeout_s` timeout, `--get-state` before and after each `--toggle` (never toggles blindly twice); `stop()` thaws first. Missing binary -> `capabilities().checkpoint = false` and the validator rejects `park = "checkpoint"`.
- **Engine-commanded sleep/wake** (`src/drivers/engine_sleep.rs`; `driver = "engine_sleep"`, `park = "sleep"`, optional `sleep_endpoints = { sleep = "/sleep", wake = "/wake", sleep_body = {}, wake_body = {} }`): a `ProcessDriver` that also POSTs the engine's sleep and wake endpoints (`DriverCaps.sleep_cmd`). Eviction (swap or idle TTL, after `park_verified`, driver capability and the I6 RAM guard) calls `sleep()`: 200 with a JSON `status` other than `asleep` is a failure, 409 `Busy` is retried until `park_timeout_s`, 503 `Insufficient`, which here is also a fallback; any error or timeout falls back to `stop` (event `park_fallback`) because after an unconfirmed sleep the process is the only state that can be trusted. The state becomes `Sleeping`; the swap's existing `wait_resources` poll then waits until the hardware monitor really shows the VRAM free before the next model starts. A Sleeping backend is never a swap victim, but its `host_ram_mib` stays accounted (`make_ram_room` reclaims it oldest-first). A request for it runs the normal activation transaction: `activate_backend` calls `wake()` (POST wake with 409 retry, confirmed by its 200 `awake`, then waits for a Ready health probe, bounded by `ready_timeout_s`), state `Starting` -> `Hot`, warm-up fires. the driver maps every wake failure (including 503, which for the engine means no RAM, not loaded or an engine failure) to `Failed`, never to the "stay parked" `Insufficient` (only a mock/other driver can produce that path); a failed wake bumps the epoch, stops the process, cold-starts it and records a `park_fallback` event. The engine's `/health` stays `ok` (even `loaded: true`) while it sleeps, so the driver's own `asleep` flag (raised before the sleep call is sent, cleared only by a definite refusal, a confirmed wake, `start()` or `stop()`) makes `health()` report `Sleeping`; a crash of the sleeping process is detected like any parked crash. A Sleeping GPU dependency never satisfies a dependency check (PR #29, `deps::satisfied`, unit-tested); the dependency loop of a transaction also wakes a non-Hot dependency through `activate_backend`, so a commanded wake applies there too (not tested: only `gpu_exclusive` models are parked, residents never sleep, and an exclusive dependency of an exclusive target is not a supported shape). Test mode never wakes it (`ensure_hot` gate). Observability: state `Sleeping` in status/UI, events `park` and `wake` (`total_ms`, strategy in `detail`), histograms `park_duration_seconds{model,strategy}` and `wake_duration_seconds{model,strategy}` (every strategy, not only sleep). Tested with the mock driver (`tests/park_sleep_cmd.rs`: round trip, wake failure -> cold restart + event, wake without VRAM, sleep failure, sleep busy past the timeout, RAM guard, unverified, swap while Sleeping + RAM reclaim, crash while Sleeping, idle TTL, test mode) and a fake HTTP engine (`tests/engine_sleep.rs`). **Not verified:** a real engine driven through the router; KV/conversation state across a sleep, a sleep with a request in flight (409 path), multi-model engines (`sleep_body = {model}`), the `container` driver (not supported: `engine_sleep` wraps the process driver only).
- Parked backends (Unloaded / Checkpointed / Sleeping) hold no VRAM, so they are never victims of a swap; they are woken by `load()` / `restore()` (no process restart, no epoch bump, so intentional ops never look like crashes; a real crash while parked is still detected). A failed `load`/`restore` cold-restarts the process; a 503 keeps it parked and surfaces `Insufficient`. Idle-TTL parking uses the same path.
- I6 on the start side: starting a model that does not fit the RAM budget first stops retained backends, oldest first, until it does (fix of the first real `engine_sleep` swap, tests `tests/sleep_ram.rs`: the reclaim used to be gated by `ram_evict_threshold_mib`, so a 14000 MiB start never reclaimed a sleeping 28000 MiB model; and `check_resources` demanded `host_ram_mib` again for a wake although a Sleeping engine already holds its RSS, which wedged the model Sleeping with every request answered 503). `check_resources` now skips the host RAM requirement for a `Sleeping` target (VRAM checks still apply). If the pre-wake steps (dependencies, resource check) fail for a parked target, the transaction stops it, records a `park_fallback` event and retries as a cold start (reclaiming retained RAM), so a failure leaves it `Stopped`/`Failed` and never stuck parked. A driver `Insufficient` from `wake()` itself still keeps the model parked (the engine is untouched). `ram_evict_threshold_mib` is now a no-op kept for config compatibility.

**Management UI phase 4 (done)** (`src/admin/{edit,ops,audit}.rs`, `src/events/mod.rs`, `src/admin/ui.html`, tests in `tests/uied.rs`):
- **Tabs (superseded by the redesign below; kept for the feature inventory):** Dashboard, Models (cards with capabilities, `config_stale` / `removed` / suppressed badges, state styles for Checkpointed/Sleeping/Unloaded/Failed, parked-RAM-held estimate from `host_ram_mib`, alias table, edit/delete forms), **Config** (monospace TOML editor, Validate = errors + structured diff + `restart_required`, Apply behind a confirm dialog showing the diff, warns when the active config changed on the server since the text was loaded, history with one-click rollback), **Keys**, **Traffic** (client-side filters on alias/backend, status class, fallback only; auto-refresh toggle), **Operations** (maintenance toggle, events, audit log), Test route. Tabs holding input (config, traffic, ops, test) are built once and only updated, so the 2 s refresh never wipes a draft; forms live in a separate dialog.
- **Structured comment-preserving edits** (`toml_edit`, in place: key order, comments and formatting of everything not touched survive; values that are already semantically equal are not rewritten): `PUT/DELETE /admin/api/config/aliases/{name}` (body = the shape of `GET /admin/api/aliases`, so a GET round-trips; PUT is a full replace of the strategy's fields, creates the alias when missing), `PUT/DELETE /admin/api/config/models/{name}` (existing models only, 404 otherwise; PUT is partial: absent = unchanged, `null` = remove the key; editable: `capabilities max_concurrency rideable ttl_idle_s park park_verified listed min_free_mib reserved_vram_mib host_ram_mib profiles depends_on upstream_model args env`; anything else, e.g. tier/driver/command/port, is refused: edit those in the Config tab). All of them run under the reload lock (`Scheduler::edit_text`: read active text, edit, validate, back up, atomic write, reload), so concurrent edits cannot overwrite each other, and `?dry_run=1` returns the validator report plus the diff of the would-be config without writing (the forms' preview step). A rejected edit returns 422 (404 for unknown names) and leaves the file and the active config untouched. Secrets: `env` values whose names contain KEY/TOKEN/SECRET/PASSWORD/PASSWD/CREDENTIAL/AUTH are returned as `<redacted>` by `/admin/api/status`, sending `<redacted>` back keeps the stored value, and a new value for such a name is refused (edit the file text instead). Note that `GET /admin/api/config` still returns the file verbatim, as before.
- **API keys:** `GET /admin/api/keys` (name, kind `env|sha256|env+sha256`, `allowed_aliases`, in-memory `last_seen_ms`, `auth_enabled`; never a secret, not even the env var name), `POST /admin/api/keys {name, allowed_aliases}` generates `sk-` + 64 hex chars from 32 bytes of `/dev/urandom`, stores only its sha256 and returns the plaintext once in that response (not in the config, audit log, events or any later read), `PUT /admin/api/keys/{name} {allowed_aliases}`, `DELETE /admin/api/keys/{name}`. Both `[[server.api_keys]]` and inline-array forms are edited in place. Creating the first key turns gateway authentication on for every client. `last_seen` is a process-wide in-memory map updated when a request authenticates; it resets on restart.
- **Events ring** (`src/events`, hangs off `Metrics`, per instance, 1000 entries, content-free): `GET /admin/api/events?limit=&kind=` newest first. Kinds: `swap` (model, victims in `from`, `total_ms`, `phases_ms` drain/park/start), `swap_failed`, `crash`, `restart`, `park_fallback` (strategy that fell back to stop and why), `backend_failed` (start failure), `config_apply|config_reload|config_rollback|config_edit` (diff summary or the rejection), `maintenance`.
- **Maintenance mode:** `GET/POST /admin/api/maintenance {on, drain?, drain_timeout_s?}`. While on, the gateway answers new `x-priority: background` requests with 503 `maintenance` (`Retry-After: 30`); interactive requests, `/health`, `/metrics`, `/v1/models` pass, nothing in flight is cancelled and no model is stopped. `drain: true` additionally blocks the call until the in-flight count over all backends is 0 or the timeout (default `scheduler.drain_timeout_s`, max 600) passes and reports `drained`; interactive traffic keeps arriving, so a busy router can time out. The flag is in memory only (cleared by a restart).
- **Audit log:** every config apply/reload/rollback, structured edit, key create/update/delete and maintenance toggle (applied or rejected, not dry runs) appends one JSON line `{time_ms, time, actor, action, summary, result}` to `<config path>.audit.jsonl`, rotated to `.audit.jsonl.1` past 1 MiB; `GET /admin/api/audit?limit=`. `actor` is the sanitised optional `x-admin-actor` header (default `admin`) — a label, not an authenticated identity. Summaries carry names and field names only: no key material, no config values, no request content.
**Audio pipeline (done, §19.1):** per-candidate first-byte budgets with a sticky window per `(alias, engine)` and one sticky 503 retry; alias `overrides` / `appends` for JSON and multipart (buffered and streaming-upload); `ffmpeg` normalization (`wav16k_mono`, optional/required) for buffered STT; duration-aware timeouts and the `fallback_max_audio_s` gate; idle-stop of on-demand (non-autostart, non-exclusive) models; the `form_tts` adapter and `GET /assets/{file}`; warm-up hooks (+ `POST /admin/api/models/{name}/warmup`); `response_headers` on models and aliases. Tested in `tests/voice.rs` against mock engines and a fake `ffmpeg` script, not against real engines or a real ffmpeg. **Not yet:** first-byte budget, sticky window and response headers on chat/completions, and all of it on WebSocket sessions; normalization for streamed uploads; a request-total (rather than time-to-first-byte) timeout; UI editing of the new fields.
**Gateway production-readiness pass (§15, tests `tests/gateway_compat.rs`, `tests/apimodels.rs`, `tests/litellm_import.rs`):** keyless compat clients, rerank path aliases, request/header timeouts, default `max_tokens`, `/model/info` for config entries (+ `litellm-import` carries `model_info`), admin exposure check, `auth_enabled`, API models need keys, `/upstream` restrictions, multipart head/parse-error hardening, bounded rewrite buffers and cold-SSE error read. **Not yet / not verified:** the engine-credential rule of `/upstream` has no test (the mock driver has no auth header); streamed uploads have no header timeout; WebSocket backpressure and the other review items (§ review-gateway 5, 8-12, 14, 15) are not addressed here.
**Gateway backlog pass (`gateway/{headers,responses,upload,ws}.rs`, tests `tests/gateway_backlog.rs`, unit tests in each module).** Items from §20 "not yet" and the Codex gateway review, each verified against the code first:

- *Multipart caps and duplicates* (PARTLY real, fixed where the router can see it). Buffered path: more than 64 fields -> 400 `bad_multipart`; a second `model` or `file` -> 400 `duplicate_field`. Streamed path: the head is now always walked up to the first file part (previously only up to `model` unless the alias had edits), capped at 32 plain fields, 16 KiB per value, 4 KiB per part header and 64 KiB total; a second `model` before the file -> 400 `duplicate_field`. **Late parts (closed in the final pass, `gateway/upload_scan.rs`):** the streamed remainder after the first file part is watched by a lightweight boundary scanner (bounded memory: one part header block <= 4 KiB plus a boundary-sized tail; it never parses part bodies). A later part named `model`, a second file part (a `filename`, or the name `file`), or a field the alias forces through `overrides`/`appends` aborts the upstream request body and the client gets 400 `duplicate_field`. **Coverage and limits:** bytes before the offending part header have already been forwarded, so the engine may have seen the start of the upload but never receives the offending part or the closing boundary (an incomplete body is rejected by the engines in practice, not guaranteed); an engine that answers before the upload ends wins the race and its response is returned; the scanner is a heuristic over `CRLF--boundary` lines, so a client that hides a part header inside a differently framed body than the engine's own parser sees is not covered. The buffered path (full parse) is unaffected.
- *Ride admission for streamed uploads* (TRUE, fixed). `stream_upload` passed `ride = false` to `prepare`; it now passes `resolved.ride` and re-resolves on `Prep::Retry` like the JSON path (a ride alias takes a free slot of the hot model, 503 `slots_full` when none, never swaps). The fallback audio gate was already applied to streamed uploads (the review item was stale) and stays. Buffered STT and `/v1/audio/speech` still admit with `ride = false` (not part of this pass).
- *Header forwarding* (TRUE, fixed; `gateway/headers.rs`). Requests to engines carry only an allowlist: `accept`, `accept-language`, `user-agent`, `idempotency-key`, `traceparent`, `tracestate`, `x-request-id`; never the client's `authorization`, `cookie`, `proxy-authorization`, `x-api-key`, `host`, `content-*`, `accept-encoding`, `x-forwarded-*` or the internal trusted marker. Responses drop hop-by-hop headers, every name listed in the upstream `Connection` header and `content-length`; when the body is transformed (alias rewrite, Responses translation) `etag`, `content-md5`, `digest`, `content-digest`, `repr-digest` are dropped as well. Applied to JSON, SSE, `/v1/audio/speech`, buffered and streamed STT. The compat `/upstream` passthrough has its own rules (§15) and WebSocket upgrades forward nothing but the engine credential.
- *Session affinity and cache attribution* (feat/session-affinity-cache-log; `gateway/session.rs`, `slotstats.rs`, `metrics/{mod,daily}.rs`, tests `tests/session_affinity.rs` + unit tests). An engine that keeps one KV slot per conversation pins it only when the request names a session: the first of `x-llm-flow-id`, `x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id`, else the body field `session_id`. The router forwards those six headers (first value of each, case-insensitive) on every upstream request path that uses the allowlist (JSON, SSE, `/v1/audio/speech`, buffered and streamed STT) when the chosen model is **local** (`tier != "remote"`; checked per candidate, so a local primary that falls back to a remote model does not leak the id). A value must be 1..=256 bytes of printable ASCII (0x20..=0x7E), otherwise that header is dropped (never repaired). The body is not edited by the router, so `session_id` reaches the engine as sent, also through the Responses -> chat translation (`session_id` is now one of the kept fields). API models (`apimodels`) never get these headers. Each finished request record (the traffic ring entry of `/admin/api/traffic`) gains `key` (configured key NAME, `none` without one; the middleware now always carries it in a task-local, independent of `metrics.per_key_labels`), `session` (first 8 hex of sha256 of the effective session id, empty when none; the raw id is never logged, stored or put in a label), `prompt_tokens`, `cached_tokens`, `cache_creation_tokens` (from `usage`: `prompt_tokens_details.cached_tokens` / `input_tokens_details.cached_tokens`, or Anthropic-style `cache_read_input_tokens` / `cache_creation_input_tokens`, including `message.usage` of a streamed `message_start`) and `slot` (only if the body carries `id_slot` or `slot_id`; never inferred). Anthropic-style usage excludes the cache from `input_tokens`, so the whole prompt is input + read + creation; OpenAI-style `prompt_tokens` includes the cached part. New series: `vram_router_prompt_tokens_total{alias,kind=new|cached}` (an engine that reports no cached count counts as all `new`) and `vram_router_requests_with_session_total{alias,has_session}`; no session label. Daily stats gain a `tokens_cached` column (added to an existing `metrics.sqlite` by `ALTER TABLE` at open) and a `key` dimension (`by_key` in `/admin/api/stats/daily`). Optional slot poll: a model with `slots_stats_path = "/slots"` (default off, local tiers, only while Hot, every 5 s, 2 s timeout, engine origin + path, the engine credential sent) feeds `vram_router_engine_slots{model,state=busy|idle}`, `vram_router_engine_slot_tokens{model,slot}` and `slots` in `/admin/api/status`. The engine documents `/slots` as one row per slot with `started`, `path`, `prompt_ms` of the running request but names no per-slot cached-token field (its `hit` is expert-lookup tiers, not a KV hit), so the parser is tolerant (array or `{"slots": [...]}`, whitelisted numeric fields only, held tokens read from the first of a few plausible names) and anything it does not recognise is simply absent. **Not yet / not verified:** nothing was run against a real engine: the `/slots` row field names, whether it lives on the API port in every deployment (the engine can serve its page and stats on a separate port), and whether a response ever exposes a slot id are unverified; the WebSocket path forwards nothing and records no session; an engine that streams usage without `include_usage` yields no token attribution.
- *Upstream `wss://`* (TRUE, fixed). `tokio-tungstenite` has the `rustls-tls-webpki-roots` feature (rustls + ring, the same stack as reqwest; one extra `webpki-roots` 0.26 in the tree). An engine `base_url` of `https://...` connects over `wss://` and verifies against the webpki roots. Tested against a local TLS echo with a self-signed certificate (certificate generated at run time with `rcgen`, a dev-dependency): handshake + echo with an explicit trust anchor, refusal with the default roots. **Not done:** a configurable private CA, so a self-signed engine certificate cannot be used through the gateway; the full `wss` path through `/v1/realtime` is not covered by an integration test (the connector is tested directly).
- */v1/responses* (PARTLY: passthrough + normalization only before; now translated for `api = "chat_only"` models, `gateway/responses.rs`). Request: `instructions`/`developer` -> `system`, `input` string/items (messages with text and image parts, `function_call`, `function_call_output`) -> chat messages (consecutive function calls merge into the preceding assistant message), function tools, `tool_choice`, `max_output_tokens`, `text.format` (`json_object`, `json_schema`), `reasoning.effort`, `parallel_tool_calls`, `temperature`, `top_p`, `seed`, `user`; `stream` adds `stream_options.include_usage`. Reply: non-streaming completion -> Response object (`message` item, one `function_call` item per tool call, `usage`, `incomplete` on `finish_reason = length`); SSE -> `response.created`, `in_progress`, `output_item.added/done`, `content_part.added/done`, `output_text.delta/done`, `function_call_arguments.delta/done`, `response.completed` (or `incomplete`), with `sequence_number`; the alias rewrite runs first so `model` is the alias. Alias `defaults`/profiles/`overrides`/`appends` and `server.default_max_tokens` are applied to the *chat* body after translation (so `chat_template_kwargs` etc. reach the engine; override keys must therefore use chat names); `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, `chat_template_kwargs`, `cache_prompt` pass through from the client. A request that cannot be translated is refused with 400 before any model is started. **Not translated:** `previous_response_id` (the router is stateless -> 400), hosted tools (`web_search`, `file_search`, ... are dropped), reasoning items and reasoning text, file/audio inputs, `include`, `store`, `background`, `truncation`, token logprobs; a non-streaming body above 8 MiB is passed through untranslated; error bodies (non-2xx) are passed through as the engine sent them; in-band error frames the router itself emits on a stream (idle timeout, upstream failure) stay chat-style `data: {"error":...}` and are turned into one Responses `error` event only when they pass through the translator. Validated against a mock chat engine only, never a real engine or an OpenAI Responses client/SDK.
- *`X-TTS-Engine`* (decision: no new option). The engine's own header already wins: response headers are copied from the engine first and `response_headers` (alias, then model) only fill names that are still absent. An operator who wants the header on an engine that does not send one sets `response_headers = { "x-tts-engine" = "name" }` on the model; there is no way to hide an engine header, deliberately.

**Gateway/STT second-opinion fixes (audit 2, items 3, 8, 12, 15):** `/upstream` attaches the router's engine credential only for a *valid* configured key (a made-up bearer token no longer qualifies; tested with a remote model that echoes the header); compat `/health` stays open in `compat_auth = "bearer"`; bearer scheme is case-insensitive, key_env comparison is constant-time, no header means no hashing; WebSocket failures before the upgrade are recorded as 502/503 (not 499), with real `queue_ms`, the fallback metric and relayed bytes/TTFB; streamed STT uploads apply `fallback_max_audio_s` (from Content-Length; chunked bodies count as unknown) and flag/count a fallback; `wav16k_mono` kills ffmpeg as soon as the output cap is hit; mid-stream SSE failures are recorded as 504/502 in metrics (the client still sees 200 and, by design, no `[DONE]`); response headers no longer panic on odd model names. **Reviewed, not changed:** the up-to-`max_retryable_body_bytes` prefix buffer of chunked uploads (needed to tell small from large; bounded per request); lazy ffmpeg normalisation (the fallback gate needs the normalised duration before dispatch); `x-resolved-model` on cold SSE names the primary because headers go out before dispatch.

**Management UI redesign (UI polish, no new APIs)** (`src/admin/ui.html` only; `tools/ui-fixture/serve.py` serves it against canned data for development): hash-routed single page (`#/overview #/aliases #/models #/traffic #/events #/config #/keys #/maintenance #/test`, `#/models/<name>` and `#/aliases/<name>` open the detail drawer), left sidebar grouped Overview / Routing / Activity / Admin (a drawer behind a Menu button on phones), and an always-visible status bar (hot model + slots, swap in progress derived from Starting/Draining/Stopping backends, maintenance, auth on/off from `/admin/api/keys`, `config_stale` and `restart_required` counts, last refresh; token and actor moved to a Session dialog). Overview is GPU lanes (stacked bar per GPU: resident reserve hatched, hot/other used, free, safety margin, 4 GiB ticks; per-GPU reserved VRAM mapped from the `gpuN` keys), a RAM bar (available, budget marker, parked-held estimate), the hot-now card with slot LEDs, resident badges and the last five events. Models are grouped by tier (remotes collapsed) with a right-side drawer holding details, start/stop behind confirm, the existing edit form and delete; Aliases has search and strategy chips, and the "routes to now" answer is computed only on demand for the opened alias through `POST /admin/api/route-test`. Events show phase-timing mini-bars for swaps. Every page is built once and only updated afterwards. One design-token set in `:root` (8 px spacing scale, type scale, radii, z-index, dark-first warm-graphite palette with a light variant under `prefers-color-scheme`); the state colours (Hot green, Starting amber, Draining/Stopping orange, parked blue, Failed red, Stopped grey) come from a single map and are the only signal colours; system font stacks only, `prefers-reduced-motion` honoured.
- **Not yet / not verified:** the UI JavaScript is exercised by static checks (markers, no external URLs, no `innerHTML`, strict CSP) and by the API tests it calls; since the redesign every page was also rendered headless (Chromium, `tools/ui-fixture/serve.py`, with the production CSP) in dark/light and at phone width with zero JS errors or CSP refusals, but dialogs, form preview/apply, start/stop, apply/rollback, the one-time key reveal, the Session dialog and the phone menu drawer were never driven interactively, and the entry animation was only checked with reduced motion forced; creating models, and editing tier/driver/command/port, is not offered by the structured editors; `park_fallback`/`crash` events come from the existing log points only; WebSocket sessions already admitted before maintenance mode are not cut.

**API models and admin hardening (done, `tests/apimodels_hardening.rs`, unit tests in `src/config/files.rs`):** config writes use an exclusively created, randomly named temp file in the config directory (never a symlink target) and keep the mode of the existing file (also for backups); non-streamed provider bodies are read incrementally with caps (32 MiB success, 64 KiB error, 1 MiB per SSE line; 502 `upstream_response_too_large`); usage seen only while flushing at EOF, or in a JSON body with a wrong Content-Type, is charged; `budget_duration` is capped at 366 days; a rejected maintenance request changes nothing and is not audited; editing or applying a key's `allowed_aliases` in the file drops its `/key/update` overlay (audited as `key.overlay_dropped`), and `GET /admin/api/keys` shows the effective list with `overlay_active`; config parse errors returned to clients and written to the audit log carry only line/column.

**Final pass (feat/final-refinements) and final status.** Five last items, each verified against the code first:

| Item | Verdict | Where | State |
|---|---|---|---|
| Late `model` / second file / alias-forced field in a streamed upload | CONFIRMED | `gateway/upload_scan.rs`, `upload.rs` (`Counted`) | done: 400 `duplicate_field`, upstream body aborted; limits in the multipart bullet above |
| WebSocket session headers | CONFIRMED | `gateway/ws.rs` (`connect_upstream`) | done: the six session headers (valid values only) go to **local** engines on the upstream upgrade; the traffic entry records the key name and session hash like HTTP; tests `tests/ws_session.rs` |
| `api_base` hostnames resolving to private/metadata addresses | CONFIRMED | `apimodels/policy.rs`, `AppState::api_http` | done: create/update-time lookup plus connect-time resolver; DNS-rebinding window narrowed, not closed (see "API models and the management API", `api_base` policy) |
| Management SQLite writes on tokio workers | CONFIRMED | `apimodels/mgmt.rs`, `admin/mod.rs` | done: `/model/new`, `/model/delete`, `/model/{id}/update`, `/key/update` and the admin delete run their locked SQLite section in `spawn_blocking`; the std mutex guard is taken and dropped entirely inside the blocking closure |
| Queued transaction cancel | CONFIRMED | `scheduler/mod.rs` (`cancel_unwanted`, `no_requesters`), `scheduler/cancel_tests.rs` | done: while a transaction waits for interactive traffic to clear or for the pool, and once more right before `run_txn`, it is cancelled if no requester is left (check and registry removal under the `txns` lock). Never after `run_txn` starts (victim selection, stop, park). Joiner polling is 50 ms; `Scheduler::txns_cancelled()` counts cancels. Before this, a disconnected requester still caused the swap to run |

Not done / known limits at the end of development: engine stdout/stderr and the Docker daemon paths are exercised only against fakes; `wss://` upstreams use the webpki roots only; the UI JavaScript was never driven interactively end to end; the dependency-wait phase of a transaction happens after victims were parked, so it is deliberately not a cancel point.

**Known limits (API models / admin, deliberately not fixed yet):**
- Budget reservations are estimates: a response longer than the reserved output cap (no client `max_tokens`, default 4096) can still overshoot.
- Arbitrary `litellm_params`/`model_info` values are stored and shown as given; only `api_key` is encrypted and redacted.
- Overlay dropping covers admin-initiated changes (structured editor, apply, reload, rollback through the admin API). A reload triggered elsewhere (signal, file watcher) keeps the overlay.
- A stored deployment whose `budget_duration` exceeds the new 366-day cap is skipped at startup with an error log.
- Parse errors from the config loader at startup (not through the admin API) are logged unscrubbed.
- Provider response size caps are fixed constants, not configuration.

---

## 22. Anthropic adapter

`src/providers/anthropic.rs` is a **pure translation library** (no HTTP, no gateway wiring) that lets a caller serve OpenAI `/v1/chat/completions`
requests with Anthropic's native Messages API (`POST /v1/messages`). API: `to_request` / `to_request_with(&Options)`, `from_response`,
`StreamTranslator` (`push` / `finish`), `translate_error`, `request_headers` (`x-api-key`, `anthropic-version: 2023-06-01`, optional merged
`anthropic-beta`). Tests: unit tests in the module and `tests/anthropic_translate.rs` (fixtures hand-written from the public documentation;
streaming transcripts fed whole, in 1-byte chunks and in pseudo-random chunk sizes must give byte-identical output).

Mapping decisions:
- `system`/`developer` messages -> top-level `system` (one string joined with a blank line; an array of blocks when any part carries `cache_control`).
- Adjacent same-role messages are merged so roles strictly alternate; empty/whitespace-only text is dropped (Anthropic rejects it); `tool` messages become
  `tool_result` blocks of a user turn, placed before any text in that turn. Assistant `tool_calls` become `tool_use` (arguments must parse to a JSON object).
- `max_tokens` is mandatory upstream: `max_completion_tokens` > `max_tokens` > `Options::default_max_tokens` (4096).
- `reasoning_effort` (`ThinkingMode`): `Budget` (default) -> `thinking {enabled, budget_tokens}` 1024 / 4096 / 16384 for low / medium / high (configurable);
  sampling parameters are then dropped (Anthropic requires temperature 1 / unset), `max_tokens` is raised above the budget when the client did not set it, the budget
  is shrunk to `max_tokens - 1` when it did, and the request is rejected when that leaves less than the 1024 minimum; forced `tool_choice` (`required`/function) disables
  thinking because Anthropic rejects the combination. `Adaptive` -> `thinking {adaptive}` + `output_config.effort`. `Off` ignores it. Anthropic documents `enabled`+budget
  as deprecated and newer models reject it: use `Adaptive` for those.
- `cache_control` on content parts, system parts and tools is copied through; the usage numbers report cache reads/writes (`prompt_tokens` = input + cache read + cache creation).
- `response_format` is a **prompt hint** appended to `system` (json_object / json_schema); there is no guarantee and no native structured-output use.
- Thinking round trip (rules: Anthropic docs "Thinking with tool use" and "Thinking blocks", platform.claude.com/docs/en/build-with-claude/thinking/reference/{tool-use,blocks}: when returning tool results send every `thinking`/`redacted_thinking` block of the turn unchanged, in order, first in `content`; editing/reordering/partially dropping a run is a 400; dropping all loses the reasoning; a setting change mid-turn silently serves the request without thinking): responses carry `message.thinking_blocks` (LiteLLM's shape: `{type:"thinking",thinking,signature}` / `{type:"redacted_thinking",data}`, in order) next to the text-only `reasoning_content`; a stream emits `reasoning_content` deltas live and each signed block once, whole, as a `delta.thinking_blocks` chunk at its `content_block_stop` (`signature_delta` is accumulated, `redacted_thinking` arrives whole). On requests an assistant message's `thinking_blocks` are rebuilt first in its content, before text and `tool_use`; an array with any malformed entry (no signature, no data, unknown type) is dropped as a whole (a partial run would be a 400); blocks that end up not forming a prefix after adjacent assistant messages were merged are dropped too. If thinking is on and the tool loop in progress (assistant turns after the last real user message) has a `tool_use` turn without leading thinking blocks, thinking is **disabled for that request** (`thinking`/`output_config` removed, temperature/top_p/top_k pass again), a `warn` log is written and `to_request_notes` returns `thinking-disabled-missing-blocks` (the gateway does not surface it as a header yet). With thinking off, replayed blocks are stripped. Budget/adaptive modes and sampling suppression are unchanged.
- Streaming: `thinking_delta` -> `reasoning_content`; tool calls get OpenAI indexes in block order; a tool call that never streams arguments gets `{}`; `ping` is ignored;
  an `error` event becomes an OpenAI-style error frame followed by `[DONE]`; an upstream that ends before `message_stop` gets a `stream_truncated` error frame.
  Errors: 529 -> 503, 500 -> 502, billing -> 402, others keep their status; `code` carries the Anthropic error type.

Not supported (each is ignored or rejected, never silently emulated): `n > 1` (rejected); non-function tools (rejected: Anthropic server tools such as web search, code
execution, computer use, MCP connector are not mapped); audio and file input parts (rejected); legacy `function`/`function_call` (rejected); `reasoning_content` text sent back in
assistant messages (ignored: only `thinking_blocks` with their signature are replayed); server-tool blocks, citations and PDF/document blocks (dropped); `seed`, `frequency/presence_penalty`, `logit_bias`,
`logprobs`, `top_logprobs`, `store`, `prediction`, `modalities`, `service_tier` (ignored); `temperature` above 1 is clamped to 1; `top_k` is passed through when present;
Batch, Files and token-counting APIs; `strict` tool schemas; model listing. Unverified: nothing here has been run against the live API (only documentation-derived fixtures; the thinking round trip in particular has never met the real API, so signature handling, the "blocks first" rule and the degrade path are unverified), and the
documentation moves quickly (extended-thinking and effort parameters in particular).
**API models (done, see "API models and the management API")** (`src/apimodels/{mod,mgmt,serve,store}.rs`, `src/providers/mod.rs`, UI page `#/api-models`; tests in `tests/apimodels.rs` against a mock OpenAI-compatible provider): management API subset, encrypted SQLite store, routing by (slashed) name, access groups and key overlays, budgets with rolling windows, streamed-usage accounting, spend metric, audit entries, persistence across restart. **Not yet / not verified:** any real provider incl. Anthropic (only mocks were used; the Anthropic path has no `anthropic-beta` support and no non-chat routes); `os.environ/NAME` key references; per-key spend (`/key/info` has no `spend`); secret rotation; the UI page was only checked by markers and the endpoint tests (not rendered in a browser); adding the first admin key by a hot reload needs a restart (the store is opened at startup); the spend flush is time-batched (5 s), not transactional with the request; deployments are not listed in `/v1/models`; a `/key/update` landing exactly between a reload's overlay hand-over and its snapshot swap is missing from the new snapshot until restart (it is persisted); with no `api_keys` at all the gateway is open, so removing every key while the store still holds deployments exposes them; a store that exists without a secret leaves the deployments unreachable (404) with only a startup error recorded; `vram_router_api_spend_usd` is the lifetime total, not the window spend.

**Audit-2 fixes (anthropic / API models):** adaptive thinking now suppresses `temperature`/`top_p`/`top_k` like budgeted thinking; the SSE line cap of API-model streams checks every newline-delimited segment of a chunk (not only the tail); a key removed from the config file also drops its persisted overlay; the 5 s spend flush runs on the blocking pool. Not yet: the management-API handlers still run their SQLite writes inline on the async worker (rare admin calls, serialised by a std mutex).
**Hardware/driver audit-2 fixes** (`hardware/mod.rs`, `drivers/{process,container}.rs`, `helper/mod.rs`): NVML keeps one instance (re-created after an error); `ProcessDriver`/`ContainerDriver` probes honour `health_timeout_s`; `ContainerDriver` classifies health like the other drivers (`unloaded_json`/`sleeping_json`) and reports the `sleep` capability; `group_alive` short-circuits on ESRCH and runs on the blocking pool; after the leader exits, `stop()` gives the group the rest of `TERM_GRACE` before SIGKILL (the group is still always killed, PR #20); the helper's docker calls are async with a timeout and kill the CLI on drop. **Not yet:** a live-GPU run of the NVML path.

**Scheduler core review fixes (fix/review-scheduler-core; `scheduler/rv1_tests.rs`, `tests/slot_queue.rs`, a test in `drivers/process.rs`):** done, mock drivers and real `sh` children. (1) Residents are restored only when `Scheduler::restore_blocked` is false: no `evict_all` model is Starting/Hot/Draining/Stopping (or unconfirmed) and no exclusive engine has an unconfirmed stop; so an on-demand non-exclusive helper started while an `evict_all` model is Hot no longer brings the residents back next to it (I5), and `plan_preview` agrees. (7) The same guard covers a swap aborted by a failed victim stop, and housekeeping's `pool_quiet` counts an unconfirmed exclusive as busy, so neither restores residents (or the home model) next to it. (8) A reload (`reconcile`, `release_target`) and `apply_pending` never replace the driver of a backend with `unconfirmed` set (that driver still owns the surviving process group); the launch change stays staged, and the next transaction retries the old driver's `stop()` first, then applies it. (9) The spawned transaction task owns a `TxnCleanup` guard: its `txns` entry and `interactive_pending` are released on any exit, a panic included (joiners see "transaction dropped"). (4) `ProcessDriver::stop()` is cancellation-safe: the process-group id and the leader handle are kept until the group is confirmed dead, so a stop dropped by the start timeout or a shutdown abort loses nothing and the next `stop()` (the cleanup in `start_backend`, shutdown) finishes the kill (PR #20's guarantee is unchanged: the group is always killed after the leader is reaped); `TERM_GRACE` is 2 s under `cfg(test)`. (2) Ordinary requests now wait for a slot of a `max_concurrency` model up to `Model::queue_timeout_s` (new, default `server.request_timeout_s`, 0 there = 1 h), not the spillover `ride` wait; streaming callers get the usual keep-alive frames while queued, `ride` keeps its short wait. **Not yet / not verified:** the start timeout in `start_backend` was left at `ready_timeout_s + 5` (with a cancellation-safe stop it no longer needs to cover the TERM/KILL windows); the non-stream queued request has no keep-alive (nothing to send before the response), and it can now take the queue wait plus `request_timeout_s`; queued requests hold `interactive_active` while they wait, which starves background work and the home restore longer (review #10); a live engine and a real uninterruptible process were not exercised; the unconfirmed-retry path of `run_txn` is covered only with mock drivers.

**Engine log ring and cloud spend guard** (`src/logring.rs`, `src/cloudguard.rs`, `tests/obs2.rs`): the process drivers (also capy-flash and cuda-checkpoint, which wrap `ProcessDriver`) push every stdout/stderr line into an in-memory ring per backend (`server.log_ring_lines`, default 300, max 5000, applied at start; each line cut to 2000 characters and scrubbed of `Bearer ...`, `sk-...` keys and `api_key=`/token/secret/password assignments; a `--- engine start ---` marker is written at each start and the ring survives engine restarts, not router restarts). `GET /admin/api/models/{name}/logs?n=200&stream=stderr|stdout|all` (admin auth; 404 unknown model, 400 bad stream; markers are always included) feeds the "Engine log" panel of the model drawer (Show/Hide, Refresh, stream filter; opens by itself for a Failed model). Spend guard: per static `remote` model, opt-in `daily_request_cap` (rolling 24 h) and `block_background`, enforced in the gateway's `prepare`, so it covers primary and fallback candidates on every request path: a model over its cap is skipped as a fallback and refused as primary with `429 daily_cap_exceeded` (+ `Retry-After`); a background request is refused with `403 background_blocked` and never reaches the model. Counters are in memory (reset on restart), shown as `cloud_guard` in `/admin/api/status` and in `/metrics` (`vram_router_cloud_guard_{requests_24h,daily_cap,refused_total}`), and in the drawer's configuration list. Validation: remote tier only, cap >= 1, `log_ring_lines` 1..=5000. **Not yet:** engine logs of `container` driver models (the helper owns them), the last log lines inside the `failed` start error (the drawer shows the panel next to it instead, to keep engine output out of client-facing errors), persistence of the guard counters, API models (they keep their own budgets), a UI form field for the two guard options.

**Small fixes (fix/small-three):** (1) the stream fast path claims its slot atomically (`try_admit_slots`, then `dispatch` with the claim; `prepare_with` uses it instead of acquiring): two streams arriving together on an idle 1-slot model no longer both take the fast path, the loser takes the queued path and gets keep-alive frames (`tests/slot_queue.rs`). A claim for a backend other than the first candidate is dropped. (2) The pool is held after a transaction only while a requester is still inside `acquire_for` and has not claimed (`Backend::seekers`): joiners that never claim or disconnected waiters no longer cost the 1.5 s claim grace (`scheduler/hard5_tests.rs`). **Not yet:** a queued transaction is not cancelled when its last requester leaves before it starts acting (it runs to completion). (3) `tests/voice.rs`: the fake ffmpeg that records its arguments is a separate script used by one test, so concurrent tests cannot truncate its args file.

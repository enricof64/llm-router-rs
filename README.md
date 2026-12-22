<div align="center">

# llm-router-rs

**One Rust binary that decides which model lives on your GPUs, and routes every request to it.**

OpenAI-compatible gateway · VRAM-aware model lifecycle manager · management UI · LiteLLM-style API models

`AGPL-3.0-only` · Rust 2024 · no GPU needed to build or test

</div>

---

A multi-GPU home or lab box usually ends up with two moving parts: a **launcher** that loads and unloads engines (llama-swap style) and an
**API proxy** that maps names to backends and keys (LiteLLM style). `llm-router-rs` replaces both with one process that knows what is in VRAM,
what is about to be, and what must never be disturbed.

```
 clients (OpenAI API, SSE, WebSocket, multipart audio)
        │
        ▼
 ┌────────────── gateway ──────────────┐   keys · access groups · budgets · priority lanes
 │  alias resolver → candidates/fallbacks │   active · ride · affinity · pinned · spillover
 └───────────────┬────────────────────┘
                 ▼
 ┌────────────── scheduler ────────────┐   one heavy model hot at a time, residents protected,
 │  pool lock · drain · swap · restore   │   free-VRAM checks, crash supervision, idle TTL, home model
 └──────┬──────────┬──────────┬────────┘
        ▼          ▼          ▼
   local engines   remote     cloud / API models
   (llama.cpp,     services   (OpenAI-compatible, Anthropic,
    basalt, ...)   (STT/TTS)   OpenRouter, ...) with budgets
```

## What it does

| Area | Highlights |
|---|---|
| **Scheduling** | VRAM/RAM-aware swaps, ordered restore of residents, `evict_all` models, declared dependencies (`depends_on`) with health gating, idle TTL, a built-in watchdog (home model, crash restart, hang detection), process-group cleanup so no GPU orphans survive. |
| **Routing** | Five alias kinds (`active`, `ride`, `affinity`, `pinned`, `spillover`), per-alias default parameters and overrides, fallbacks that happen *before* the first response byte, priority lanes (interactive vs background). |
| **Streaming first** | SSE, chunked audio and WebSocket (`ws://` and `wss://`) pass through without buffering; in-flight work is never killed by a swap; keep-alive frames during cold starts. |
| **Audio** | STT/TTS pipelines with per-candidate first-byte budgets, sticky engine selection, optional `ffmpeg` normalisation, multipart streaming uploads. |
| **API models** | Remote deployments registered at runtime through a LiteLLM-compatible management subset (`/model/new`, `/key/update`, ...): encrypted key store (XChaCha20-Poly1305), access groups, reserved budgets and a rolling spend ledger, OpenAI-to-Anthropic translation including thinking blocks. |
| **Compatibility** | OpenAI Chat Completions, Embeddings, Rerank, Audio, a `/v1/responses` translation layer, plus a llama-swap-compatible listener so existing clients keep working during a migration (`litellm-import` converts a LiteLLM config). |
| **Operations** | Management UI, config hot reload with validation, diff and rollback, audit log, Prometheus `/metrics`, per-engine log ring, daily statistics in SQLite, optional spend guard for cloud fallbacks, `ctl` for scripts and AI agents. |

## Quick start

```sh
cargo test                                   # unit + integration tests, no GPU needed
cp config.example.toml config.toml           # then edit models, aliases and keys
cargo run --release -- --config config.toml
```

Real GPU statistics need NVML: build with `--features nvml`. Without it the router runs on a built-in system monitor, which is what the
tests use.

Optional pieces:

```sh
# host-side helper that starts/stops named containers through a Unix socket allow-list (the Docker socket is never mounted into the router)
cargo run --bin vram-router-helper -- --config helper.toml --socket /run/vram-router/helper.sock

# migrate a LiteLLM config into router aliases
cargo run --bin litellm-import -- litellm/config.yaml > aliases.toml
```

Everything in this repository is generic. Deployment-specific configuration (aliases, hosts, keys, secrets) belongs **outside** version control.

## Management UI

Served on the admin listener at `/ui` (default `http://127.0.0.1:8084/ui`): one embedded HTML page, no build step, no external assets.

- **Overview** with per-GPU VRAM lanes and live backend states
- **Aliases, models, keys, API models** with structured, comment-preserving edits
- **Traffic, events, metrics**, daily statistics and a per-engine **log panel**
- **Config editor** with validation, diff, history and rollback
- **Route dry run**: ask what a request would hit, without starting anything

Protect it with `server.admin_token_env`. See [ARCHITECTURE.md](ARCHITECTURE.md) §12-§15 for the admin surface.

## Test mode and `ctl` (for AI agents)

When you benchmark or debug other inference engines on the same GPUs, hold the pool so the router does not reload a model on top of your experiment.
While test mode is on, a request for a model that is not already Hot gets `503` (`test_mode`, `Retry-After: 30`), the watchdog restores and parks
nothing, and crashed backends are not restarted. Requests in flight and Hot backends are unaffected. It always expires (default 4 h, max 24 h) and
is not persisted across restarts.

```sh
export VRAM_ROUTER_ADMIN_TOKEN=...    # only if server.admin_token_env is set (or pass --token-env VAR)
vram-router ctl test-mode on --ttl 2h --reason "benchmarking engine X"
vram-router ctl test-mode status
vram-router ctl test-mode off         # always turn it off when finished; the TTL is only a safety net
vram-router ctl status                # backends and states
```

Add `--json` for machine-readable output and `--admin http://host:port` if the admin listener is not `http://127.0.0.1:8084`.
TTL units: `30m`, `2h`, `1h30m`, `90s`, `1d`.

## Status

The scheduler, resolver, gateway, drivers, management UI, API models and audio pipeline are implemented and covered by **more than 400 tests** against
mock engines, and the project has been through several independent security and correctness reviews. It runs on a real two-GPU server.

Be aware of the limits, all listed in [ARCHITECTURE.md](ARCHITECTURE.md) §20:

- park strategies other than `stop` (`unload`, `sleep`, `cuda-checkpoint`) are implemented but only enabled per model after a measured spike (`park_verified`);
- nothing outside the mock suite is exercised in CI: real engines, real providers and a real Docker daemon are verified by hand;
- `/v1/responses` is translated for chat-only models, stateless (no `previous_response_id`).

## Documentation

| | |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Design, invariants, scheduler transactions, audio pipeline, API models, what is done and what is not |
| [config.example.toml](config.example.toml) | Every configuration section with commented examples |

## License

AGPL-3.0-only. Contributions need a `Signed-off-by` line (DCO).

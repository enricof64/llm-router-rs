# llm-router-rs

A single-binary, OpenAI-compatible **router and GPU model lifecycle manager** written in Rust. It replaces a model launcher (llama-swap style)
and an API proxy (LiteLLM style) on a small multi-GPU box:

- **VRAM/RAM-aware scheduling** — one heavy model hot at a time, residents (speech, embeddings) protected, real free-VRAM checks, ordered restore.
- **Dynamic aliases** — `active` / `ride` / `affinity` / `pinned` / `spillover`, per-alias default parameters, fallbacks before the first response byte.
- **Streaming first** — SSE, chunked audio and WebSocket pass-through without buffering; in-flight work is never killed by a swap.
- **Anthropic adapter (library)** — pure OpenAI <-> Anthropic Messages translation in `src/providers/anthropic.rs` (not wired into the gateway yet; ARCHITECTURE §22).
- **API models** — remote/cloud deployments registered at runtime through a LiteLLM-compatible management subset (`/model/new`, `/key/update`, ...): encrypted key store, access groups, per-deployment budgets and spend.
- **Crash supervision**, priority lanes (interactive vs background), and process-group cleanup (no orphan GPU processes).

Status: **Phase 2** (core scheduler, resolver, gateway, drivers) is implemented and tested against mock engines, plus a **management UI v1**
on the admin listener (`/ui`: overview with per-GPU VRAM lanes, aliases, models, traffic, events, config editor, keys, maintenance, route dry run; one embedded HTML page, no build step; optional bearer token via
`server.admin_token_env`). See [ARCHITECTURE.md](ARCHITECTURE.md)
for the design and what is still missing, and [config.example.toml](config.example.toml) for the configuration shape. Everything in this repository
is generic; deployment-specific configuration (aliases, hosts, keys) belongs outside version control.

Residents that live in **other containers** are controlled through `vram-router-helper`, a small host-side binary with a Unix-socket allow-list
(`start`/`stop`/`status` of named containers only; the Docker socket is never mounted into the router) and `driver = "container"` — see
ARCHITECTURE §16.1.

```sh
cargo test                       # unit + integration tests (no GPU needed)
cargo run -- --config config.toml
cargo run --bin vram-router-helper -- --config helper.toml --socket /run/vram-router/helper.sock
cargo run --bin litellm-import -- litellm/config.yaml > aliases.toml   # migration helper
```

## Test mode and `ctl` (AI agent usage)

When you benchmark or debug other inference engines on the same GPUs, hold the pool so the router does not reload a model on top of your experiment.
While test mode is on, requests for a model that is not already Hot get `503` (`test_mode`, `Retry-After: 30`), the watchdog restores and parks
nothing, and crashed backends are not restarted. Requests in flight and Hot backends are unaffected; `POST /admin/api/models/{name}/start|stop` still work.
It always expires (default 4 h, max 24 h) and is not persisted across restarts.

```sh
export VRAM_ROUTER_ADMIN_TOKEN=...   # only if server.admin_token_env is set (or name another variable with --token-env VAR)
vram-router ctl test-mode on --ttl 2h --reason "benchmarking engine X"   # enter; exit code 0 = on
vram-router ctl test-mode status                                         # on/off, expiry, reason
vram-router ctl test-mode off                                            # leave; exit code 0
vram-router ctl status                                                   # backends and states, test mode
```

Add `--json` for machine-readable output and `--admin http://host:port` if the admin listener is not `http://127.0.0.1:8084`. TTL units: `30m`, `2h`,
`1h30m`, `90s`, `1d`. Turning it off reloads nothing by itself: the built-in watchdog restores residents and the home model on its next
housekeeping tick. Agents should always run `test-mode off` when finished (and rely on the TTL only as a safety net).

License: AGPL-3.0-only.

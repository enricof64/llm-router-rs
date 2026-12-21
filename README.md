# llm-router-rs

A single-binary, OpenAI-compatible **router and GPU model lifecycle manager** written in Rust. It replaces a model launcher (llama-swap style)
and an API proxy (LiteLLM style) on a small multi-GPU box:

- **VRAM/RAM-aware scheduling** — one heavy model hot at a time, residents (speech, embeddings) protected, real free-VRAM checks, ordered restore.
- **Dynamic aliases** — `active` / `ride` / `affinity` / `pinned` / `spillover`, per-alias default parameters, fallbacks before the first response byte.
- **Streaming first** — SSE, chunked audio and WebSocket pass-through without buffering; in-flight work is never killed by a swap.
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

License: AGPL-3.0-only.

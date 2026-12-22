#!/usr/bin/env python3
"""Fixture server for developing the management UI without GPUs or a running router.

Serves the real `src/admin/ui.html` at /ui and canned (but realistic, generic) JSON for every /admin/api/* endpoint:
two GPUs, residents, a hot model with busy slots, parked/sleeping/failed models, remotes, ~48 aliases, traffic with a
fallback and a 503, events, audit entries, keys, config history. Stateful where it helps (start/stop/maintenance).
Standard library only.   usage: python3 tools/ui-fixture/serve.py [--port 18400] [--ui src/admin/ui.html] [--maintenance]
"""
import argparse, json, random, re, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NOW = int(time.time() * 1000)
random.seed(7)

def model(tier, caps=(), slots=1, **kw):
    m = {"args": ["--host", "127.0.0.1", "--port", "{port}"], "autostart": tier != "gpu_exclusive", "capabilities": list(caps),
         "config_stale": False, "cpu_fallback": None, "depends_on": [], "env": {"CUDA_VISIBLE_DEVICES": "0", "API_TOKEN": "<redacted>"},
         "evict_all": False, "host_ram_mib": 0, "listed": True, "max_concurrency": slots, "min_free_mib": {}, "park": None,
         "park_verified": False, "profiles": [], "profiles_full": {}, "removed": False, "reserved_vram_mib": {}, "rideable": False,
         "suppressed": False, "tier": tier, "ttl_idle_s": 0, "upstream_model": kw.pop("up", "model")}
    m.update(kw)
    return m

MODELS = {
    "embedder": model("gpu_resident", ["embeddings"], reserved_vram_mib={"gpu0": 1536}, cpu_fallback="embedder-cpu", up="bge-m3"),
    "reranker": model("gpu_resident", ["rerank"], reserved_vram_mib={"gpu0": 1024}, cpu_fallback="reranker-cpu", up="bge-reranker-v2-m3"),
    "whisper-cpp": model("gpu_resident", ["stt"], reserved_vram_mib={"gpu1": 2048}, up="whisper"),
    "chatterbox": model("gpu_resident", ["tts"], reserved_vram_mib={"gpu0": 4096}, up="chatterbox"),
    "embedder-cpu": model("always_on_cpu", ["embeddings"], up="bge-m3"),
    "reranker-cpu": model("always_on_cpu", ["rerank"], up="bge-reranker-v2-m3"),
    "ocr": model("always_on_cpu", ["ocr"], up="ocr"),
    "qwen4-35b": model("gpu_exclusive", ["chat"], 3, rideable=True, park="unload", park_verified=False, ttl_idle_s=0, min_free_mib={"gpu0": 9000, "gpu1": 9000},
                       host_ram_mib=20000, profiles=["nothink"], profiles_full={"nothink": {"cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}},
                       depends_on=["embedder", "whisper-cpp"], up="qwen4-35b"),
    "qwen3-8-27b": model("gpu_exclusive", ["chat"], 1, park="unload", park_verified=True, ttl_idle_s=300, host_ram_mib=12000, up="qwen3.8-27b"),
    "coder-14b": model("gpu_exclusive", ["chat"], 2, park="sleep", ttl_idle_s=600, host_ram_mib=16000, up="coder-14b"),
    "mistral-5-nano": model("gpu_exclusive", ["chat"], 2, evict_all=True, host_ram_mib=52000, ttl_idle_s=300, config_stale=True, up="mistral-5-nano"),
    "qwen-image": model("gpu_exclusive", ["images"], 1, ttl_idle_s=120, up="qwen-image"),
    "legacy-model": model("gpu_exclusive", ["chat"], 1, removed=True, up="legacy"),
    "openrouter": model("remote", ["chat"], 64, up="vendor/model-large"),
    "stt-fallback": model("remote", ["stt"], 8, up="stt-fallback-up"),
}
for i in range(10):
    MODELS[f"remote-svc-{i}"] = model("remote", ["chat"], 16, listed=False, up=f"svc-{i}")

STATE = {"embedder": "Hot", "reranker": "Hot", "whisper-cpp": "Hot", "chatterbox": "Hot", "embedder-cpu": "Hot", "reranker-cpu": "Hot", "ocr": "Hot",
         "qwen4-35b": "Hot", "qwen3-8-27b": "Unloaded", "coder-14b": "Sleeping", "mistral-5-nano": "Stopped", "qwen-image": "Failed", "legacy-model": "Hot",
         "openrouter": "Hot", "stt-fallback": "Hot"}
for i in range(10):
    STATE[f"remote-svc-{i}"] = "Hot"
INFLIGHT = {"qwen4-35b": 2, "embedder": 1, "whisper-cpp": 0, "legacy-model": 0}
ERR = {"qwen-image": "start failed: engine exited before ready (exit code 1)"}

def status():
    backends = [{"config_stale": MODELS[n]["config_stale"], "in_flight": INFLIGHT.get(n, 0), "last_error": ERR.get(n), "name": n,
                 "removed": MODELS[n]["removed"], "state": STATE[n], "suppressed": False, "tier": MODELS[n]["tier"]} for n in MODELS]
    return {"backends": backends, "config": {"restart_required": ["server.listen", "scheduler.housekeeping_ms"]},
            "gpus": [{"index": 0, "uuid": "GPU-0000", "total_mib": 16311, "used_mib": 13689, "free_mib": 2622},
                     {"index": 1, "uuid": "GPU-1111", "total_mib": 16311, "used_mib": 15321, "free_mib": 990}],
            "last_swap_ms": 23410, "mem_available_mib": 41200, "mem_budget_mib": 38800, "models": MODELS, "swap_count": 14, "vram_reserve_mib": 4608}

STRATS = ["pinned"] * 30 + ["active"] * 5 + ["affinity"] * 3 + ["spillover"] * 2
def aliases():
    out = []
    names = ["local-hot", "local-nothink", "local-tastiera", "coding", "deep-think", "smart-auto", "local-embed", "local-rerank", "whisper-1", "tts-1"] + \
            [f"client-{i:02d}" for i in range(38)]
    for i, n in enumerate(names):
        s = STRATS[i % len(STRATS)] if i > 9 else ["active", "active", "active", "affinity", "pinned", "spillover", "pinned", "pinned", "pinned", "pinned"][i]
        a = {"name": n, "strategy": s, "targets": [random.choice(["qwen4-35b", "qwen3-8-27b", "embedder", "openrouter"])], "fallbacks": [],
             "defaults": random.choice([{}, {"temperature": 0.2}, {"reasoning_effort": "high", "temperature": 0.6}])}
        if s == "active":
            a.update({"mode": "ride" if "nothink" in n or "tastiera" in n else "hot", "defaults_profile": "nothink" if "nothink" in n or "tastiera" in n else None, "targets": [], "fallbacks": ["qwen4-35b"]})
        if s == "affinity":
            a.update({"preferred": "qwen3-8-27b", "targets": ["qwen4-35b", "qwen3-8-27b"]})
        if s == "spillover":
            a.update({"targets": ["qwen4-35b", "openrouter"], "overflow_context_tokens": 100000, "queue_timeout_ms": 20000})
        if n == "whisper-1":
            a["targets"], a["fallbacks"] = ["whisper-cpp"], ["stt-fallback"]
        out.append(a)
    return {"aliases": out}

def traffic():
    rows = []
    for i in range(80):
        st = random.choices([200, 200, 200, 200, 200, 503, 499, 502], k=1)[0]
        fb = st == 200 and random.random() < 0.12
        al = random.choice(["local-nothink", "local-hot", "coding", "client-03", "whisper-1", "local-embed", "client-11"])
        rows.append({"alias": al, "backend": "stt-fallback" if al == "whisper-1" and fb else random.choice(["qwen4-35b", "embedder", "whisper-cpp"]), "bytes": random.randint(300, 60000),
                     "cancelled": st == 499, "duration_ms": random.randint(40, 9000), "fallback_used": fb, "id": f"req-{NOW - i * 4100:x}{i:04x}",
                     "priority": random.choice(["interactive"] * 5 + ["background"]), "queue_wait_ms": random.choice([0, 0, 0, 12, 640]),
                     "status": st, "swap_ms": random.choice([0] * 9 + [23400]), "time_ms": NOW - i * 4100, "ttfb_ms": random.randint(20, 900)})
    return {"requests": rows}

def events():
    t = NOW
    return {"maintenance": MAINT["on"], "events": [
        {"seq": 9, "kind": "swap", "model": "qwen4-35b", "from": "mistral-5-nano", "ok": True, "detail": "evict_all restore", "phases_ms": {"drain": 410, "park": 2100, "start": 20800}, "total_ms": 23410, "time_ms": t - 60000},
        {"seq": 8, "kind": "park_fallback", "model": "qwen3-8-27b", "from": None, "ok": True, "detail": "park=unload not verified, stopped instead", "phases_ms": None, "total_ms": None, "time_ms": t - 90000},
        {"seq": 7, "kind": "swap_failed", "model": "qwen-image", "from": "qwen4-35b", "ok": False, "detail": "insufficient resources: gpu1 free 990 MiB < required 8000 MiB", "phases_ms": {"drain": 0, "park": 0, "start": 0}, "total_ms": None, "time_ms": t - 240000},
        {"seq": 6, "kind": "crash", "model": "embedder", "from": None, "ok": False, "detail": "embedder exited", "phases_ms": None, "total_ms": None, "time_ms": t - 900000},
        {"seq": 5, "kind": "restart", "model": "embedder", "from": None, "ok": True, "detail": "restart after crash (attempt 1)", "phases_ms": None, "total_ms": 3100, "time_ms": t - 897000},
        {"seq": 4, "kind": "config_apply", "model": None, "from": None, "ok": True, "detail": "1 alias changed, 1 model changed", "phases_ms": None, "total_ms": None, "time_ms": t - 3600000},
        {"seq": 3, "kind": "maintenance", "model": None, "from": None, "ok": True, "detail": "on", "phases_ms": None, "total_ms": None, "time_ms": t - 7200000}]}

AUDIT = {"entries": [
    {"action": "config.apply", "actor": "admin", "result": "applied", "summary": "1 alias changed, 1 model changed", "time": "2026-12-22T09:12:01Z", "time_ms": NOW - 3600000},
    {"action": "key.create", "actor": "alice", "result": "applied", "summary": "key ci-runner (allowed_aliases: local-nothink)", "time": "2026-12-22T08:40:12Z", "time_ms": NOW - 5000000},
    {"action": "config.rollback", "actor": "admin", "result": "rejected", "summary": "backup name not found", "time": "2026-12-21T22:01:44Z", "time_ms": NOW - 90000000}]}
KEYS = {"auth_enabled": True, "keys": [
    {"allowed_aliases": ["*"], "kind": "env", "last_seen_ms": NOW - 2000, "name": "default"},
    {"allowed_aliases": ["local-nothink", "local-embed"], "kind": "sha256", "last_seen_ms": NOW - 600000, "name": "ci-runner"},
    {"allowed_aliases": ["whisper-1", "tts-1"], "kind": "sha256", "last_seen_ms": None, "name": "voice-client"},
    {"allowed_aliases": ["coding", "deep-think", "local-hot", "smart-auto", "client-03", "client-04", "client-05"], "kind": "sha256", "last_seen_ms": NOW - 86400000, "name": "workstation"}]}
HISTORY = {"backups": [{"name": f"config.toml.bak-{NOW - d * 3600000}", "size_bytes": 11000 + d * 17, "timestamp_ms": NOW - d * 3600000} for d in (1, 5, 26, 70)]}
MAINT = {"on": False, "in_flight": 3}

def route_test(body):
    a = body.get("alias", "")
    swap = a in ("deep-think",)
    return {"ok": True, "http_status": 200, "verdict": "swap" if swap else "serve_now", "reasons": ["mistral-5-nano would evict all residents; they are restored afterwards"] if swap else ["qwen4-35b is already Hot"],
            "resolved": {"backend": "mistral-5-nano" if swap else "qwen4-35b", "fallbacks": ["openrouter"], "ride": a == "local-tastiera", "defaults": {"temperature": 0.6} if swap else {}, "state": "Stopped" if swap else "Hot"},
            "would_start": swap, "would_swap": swap, "would_stop": ["qwen4-35b", "embedder", "reranker", "whisper-cpp", "chatterbox"] if swap else [], "dependencies_to_start": [], "restores": []}

class H(BaseHTTPRequestHandler):
    ui = None
    def log_message(self, *a): pass
    def send(self, code, obj, ctype="application/json"):
        b = obj if isinstance(obj, bytes) else (json.dumps(obj) if ctype == "application/json" else str(obj)).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        if ctype.startswith("text/html"): self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/ui", "/ui/"): return self.send(200, Path(self.ui).read_bytes(), "text/html; charset=utf-8")
        routes = {"/admin/api/status": status, "/admin/status": status, "/admin/api/aliases": aliases, "/admin/api/traffic": traffic, "/admin/api/events": events,
                  "/admin/api/audit": lambda: AUDIT, "/admin/api/keys": lambda: KEYS, "/admin/api/config/history": lambda: HISTORY, "/admin/api/maintenance": lambda: MAINT}
        if p in routes: return self.send(200, routes[p]())
        m = re.match(r"/admin/api/models/([^/]+)/logs$", p)
        if m:
            n = m.group(1)
            if n not in MODELS: return self.send(404, {"error": f"unknown model {n}"})
            ls = [{"ts_ms": NOW - 60000 + i * 900, "stream": "router" if i == 0 else ("stderr" if i % 3 else "stdout"), "text": "--- engine start ---" if i == 0 else f"fixture engine line {i}: loading tensors, api_key=<redacted>"} for i in range(40)]
            return self.send(200, {"model": n, "stream": "all", "lines": ls, "total_seen": 40})
        if p == "/admin/api/config": return self.send(200, Path("config.example.toml").read_text() if Path("config.example.toml").exists() else "# config\n", "text/plain")
        self.send(404, {"error": "not found"})
    def body(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        try: return json.loads(self.rfile.read(n) or b"{}")
        except Exception: return {}
    def do_POST(self):
        p, b = self.path.split("?")[0], self.body()
        m = re.match(r"/admin/api/models/([^/]+)/(start|stop)$", p)
        if m:
            n, act = m.groups(); STATE[n] = "Hot" if act == "start" else "Stopped"; ERR.pop(n, None); return self.send(200, {"ok": True, "model": n, "state": STATE[n]})
        if p == "/admin/api/route-test": return self.send(200, route_test(b))
        if p == "/admin/api/maintenance": MAINT["on"] = bool(b.get("on")); return self.send(200, MAINT)
        if p == "/admin/api/keys": return self.send(200, {"applied": True, "key": "sk-FIXTURE" + "0" * 54, "name": b.get("name"), "diff": {}})
        if p.startswith("/admin/api/config"): return self.send(200, {"ok": True, "applied": True, "errors": [], "diff": {"aliases_added": ["x"], "aliases_changed": [], "aliases_removed": [], "models_changed": []}, "restart_required": [], "config_stale": [], "backup": "config.toml.bak-1"})
        self.send(404, {"error": "not found"})
    do_PUT = do_POST
    do_DELETE = do_POST

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=18400); ap.add_argument("--ui", default="src/admin/ui.html"); ap.add_argument("--maintenance", action="store_true")
    a = ap.parse_args(); H.ui = a.ui; MAINT["on"] = a.maintenance
    print(f"fixture UI on http://127.0.0.1:{a.port}/ui"); ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()

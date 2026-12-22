# Niblit Cognitive Cloud Runtime (Phase Ω.9)

A **governed, observable, adaptive multi-model inference runtime** — the distributed cognitive execution layer for the Niblit ecosystem.

> **Backward compatible**: all existing HuggingFace-style, llama.cpp, and QwenLocalBrain-compatible APIs are fully preserved.

## Runtime role in the ecosystem

This repository is the canonical **runtime orchestration authority** in the Niblit ecosystem.
It interoperates with:

- `riddo9906/Niblit` (cognition + governance authority)
- `riddo9906/niblit-lean-algos` (execution cognition authority)

## What changed in Phase Ω.9

The server is no longer just a GGUF inference endpoint.  It has evolved into:

| Layer | Module | Purpose |
|---|---|---|
| **Model Orchestration** | `app/model_orchestrator.py` | Trust-scored, latency-aware multi-model routing |
| **Cognitive Envelope** | `app/cognitive_envelope.py` | Schema-v2 request enrichment (backward compat) |
| **Constitutional Governance** | `app/cloud_governance.py` | Seven constitutional laws + cloud safety guards |
| **Temporal Coherence** | `app/temporal_sync.py` | Epoch tracking, coherence EMA, drift detection |
| **Reflection Engine** | `app/reflection_engine.py` | Quality telemetry, JSONL persistence, auto-reflection |
| **Attention Economy** | `app/attention_allocator.py` | Salience-weighted request prioritization |
| **Trading Bridge** | `app/trading_runtime_bridge.py` | niblit-lean-algos signal/regime integration |
| **Event Bus** | `app/event_bus.py` | Structured events aligned with Niblit Ω.7 constants |
| **Node Identity** | `app/node_identity.py` | Stable fingerprint, cluster/swarm readiness stubs |
| **Federation Stubs** | `app/federation.py` | Node registration/discovery/heartbeat/governance sync stubs |

## Features

- Hugging Face-style chat completions endpoint (`/v1/chat/completions`)
- Hugging Face-style inference endpoint (`/models/{model}`)
- **Drop-in llama-server replacement** for Niblit's `QwenLocalBrain` HTTP backend
  - Handles `"model": "local"` alias automatically
  - Responds to all probe endpoints: `GET /health`, `GET /v1/models`, `GET /props`
  - Supports legacy `POST /completion` endpoint
- Multi-model orchestration with trust + latency scoring
- Optional cognitive envelope (schema v2) — plain requests still work
- Constitutional governance (7 laws + cloud safety guards)
- Temporal epoch synchronization
- Cognitive telemetry via JSONL reflection logs
- Attention economy (salience-based request prioritization)
- Trading cognition bridge (reads niblit-lean-algos signal files)
- Structured event bus aligned with Niblit Phase Ω.7
- Node identity + cluster readiness stubs for future swarm cognition
- Federation preparation endpoints and runtime federation manager stubs
- Portable runtime operations toolkit in `tools/`

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8791
```

## Connecting Niblit to this server

Set the following environment variables in your **Niblit** deployment:

```bash
NIBLIT_LLAMA_SERVER_URL=https://<your-cloud-server>.fly.dev
NIBLIT_GGUF_BACKEND=http
NIBLIT_LLAMA_SERVER_TIMEOUT=300
```

Niblit's `QwenLocalBrain` will then:
1. Probe `https://<your-cloud-server>/health` → `200 OK` ✅
2. Call `POST /v1/chat/completions` with `"model": "local"` → handled ✅
3. Fall back to `POST /completion` if needed → handled ✅

## Configuration

See `.env.example` for all options.

### Core

| Variable | Default | Description |
|---|---|---|
| `GGUF_MODELS_JSON` | `{}` | JSON map of `model_id → gguf_path` |
| `DEFAULT_MODEL_ID` | first model | Default model if request omits model |
| `COMPAT_PREFIXES` | `hf,local,kimi,claude` | Compatibility URL prefixes |
| `N_CTX` | `16384` | llama.cpp context length (16K target) |
| `N_THREADS` | `4` | llama.cpp thread count |
| `NIBLIT_N_BATCH` | `1024` | llama.cpp batch size hint |
| `NIBLIT_N_UBATCH` | `512` | llama.cpp micro-batch size hint |
| `NIBLIT_CONTEXT_RESERVE_TOKENS` | `512` | reserved context for stability guards |

### Model identity contract

`GGUF_MODELS_JSON` bypasses filename discovery, so its keys must be canonical
model ids and every path must hold the artifact pinned for that id in
`config/model-artifact-identities.json`.
`tests/test_env_model_map_contract.py` enforces the key, the filename, the
GGUF metadata name and the SHA-256, and CI runs that file before the general
suite. After a deliberate artifact change (quant upgrade, new build),
regenerate the pins and commit the diff:

```bash
python scripts/pin_model_artifacts.py
```

Metadata and digest verdicts are cached by file identity, so the parse cost is
paid once per artifact version. `NIBLIT_MODEL_MAP_SKIP_DIGEST=1` skips the
digest stage for a fast local run and reports a skip, never a pass.

### Cognitive Runtime (Phase Ω.7)

| Variable | Default | Description |
|---|---|---|
| `NIBLIT_MO_ENABLED` | `1` | Enable model orchestrator |
| `NIBLIT_CG_ENABLED` | `1` | Enable constitutional governance |
| `NIBLIT_CG_STRICT` | `1` | Strict mode (blocks violations) |
| `NIBLIT_CG_MAX_TOKENS` | `8192` | Hard token ceiling |
| `NIBLIT_CG_MAX_CONTEXT_TOKENS` | `16384` | Hard prompt+completion context ceiling |
| `NIBLIT_RE_ENABLED` | `1` | Enable reflection engine |
| `NIBLIT_AA_ENABLED` | `1` | Enable attention economy |
| `NIBLIT_TRADING_BRIDGE_ENABLED` | `1` | Enable trading bridge |

### Trading API

Trading endpoints (`/trading/*`) are **disabled by default** and require an
operator bearer token. There is no default token.

| Variable | Default | Description |
|---|---|---|
| `NIBLIT_TRADING_API_TOKEN` | unset | Bearer token (>= 32 chars) for `/trading/*`. Unset or too short -> every trading route returns 503. |
| `NIBLIT_GGUF_VALIDATION_TIMEOUT_SECONDS` | `20` | Bounded timeout for GGUF trade validation; a timeout is a rejection. |
| `NIBLIT_INTRADAY_ADVISOR_MODEL` | `qwen2.5-coder-3b` | Served model ID for the intraday GGUF advisor (must match 8791's model list). |
| `NIBLIT_INTRADAY_ADVISOR_TIMEOUT_SECONDS` | `10` | Primary endpoint timeout for the intraday advisor; a slow model cannot hold up trading. |
| `NIBLIT_INTRADAY_ADVISOR_FALLBACK_TIMEOUT_SECONDS` | `20` | Ollama fallback endpoint timeout for the intraday advisor. |

Send `Authorization: Bearer <token>`. A missing or invalid token returns 401
before any handler runs, so no intent, ticket or execution state is consumed.

GGUF trade validation **fails closed**: an unavailable model, missing market or
portfolio evidence, malformed or unrecognised JSON, a timeout or an inference
error all produce `approved: false` with an explicit `status`. An approval is
not order authorisation — Freqtrade delivery still requires an existing Core
human ticket, remains disabled unless `FREQTRADE_ENABLED=1`, and the legacy
`execute()` path always reports `execution_blocked`. See
`docs/R16_PHASE1_SAFETY_GOVERNANCE.md`.

## API

### Existing endpoints (unchanged)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health`, `/healthz` | Health probe |
| `GET` | `/props` | Legacy llama-server probe |
| `GET` | `/v1/models` | List models |
| `GET` | `/v1/models/{id}` | Get model info |
| `POST` | `/v1/chat/completions` | Chat completions (OpenAI-style) |
| `POST` | `/completion` | Legacy llama-server completion |
| `POST` | `/models/{model}` | HuggingFace inference API |
| `POST` | `/{prefix}/...` | Compatibility prefix routes |

### New cognitive endpoints (Phase Ω.9)

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/cognitive/chat` | Enriched chat with cognitive metadata |
| `GET` | `/v1/runtime/status` | Full runtime snapshot |
| `GET` | `/v1/runtime/coherence` | Temporal coherence state |
| `GET` | `/v1/runtime/governance` | Constitutional governance stats |
| `GET` | `/v1/runtime/attention` | Attention economy metrics |
| `GET` | `/v1/runtime/models` | Model orchestration health |
| `GET` | `/v1/runtime/reflection` | Reflection engine telemetry |
| `GET` | `/v1/runtime/trading` | Trading cognition bridge state |
| `GET` | `/v1/runtime/epoch` | Current epoch and coherence |
| `GET` | `/v1/runtime/mode` | Runtime mode + resource adaptation posture |
| `GET` | `/v1/runtime/node` | Node identity + federation posture |
| `GET` | `/v1/runtime/topology` | Topology/profile/federation compatibility summary |
| `GET` | `/v1/runtime/diagnostics` | Runtime health/pressure/coherence/governance diagnostics |
| `GET` | `/metrics/cognitive` | Cognitive telemetry metrics |
| `GET` | `/metrics/coherence` | Coherence metrics |
| `GET` | `/metrics/governance` | Governance metrics |
| `GET` | `/metrics/models` | Model health metrics |
| `GET` | `/cluster/status` | Cluster status (single-node) |
| `GET` | `/cluster/identity` | Node identity |
| `GET` | `/cluster/capabilities` | Node capabilities |
| `GET` | `/federation/status` | Federation manager status (stub) |
| `GET` | `/federation/peers` | Known peers (stub) |
| `POST` | `/federation/register` | Node registration stub |
| `POST` | `/federation/discover` | Cluster discovery stub |
| `POST` | `/federation/heartbeat` | Runtime heartbeat stub |
| `POST` | `/federation/governance/sync` | Governance synchronization stub |
| `POST` | `/federation/epoch/sync` | Temporal epoch synchronization stub |

### Cognitive Envelope (optional)

Any chat request can optionally include cognitive envelope fields.  Plain
requests that omit these fields are fully backward compatible:

```json
{
  "model": "qwen2.5-0.5b",
  "messages": [{"role": "user", "content": "Hello"}],
  "intent": "analytical",
  "execution_mode": "balanced",
  "coherence_score": 0.91,
  "constitutional_priority": "safety",
  "attention_budget": 0.8,
  "resource_mode": "balanced",
  "epoch_tag": "epoch_4421",
  "governance": {"governance_mode": "normal"},
  "temporal": {"coherence_score": 0.91}
}
```

## Architecture

See [architecture.md](architecture.md) for a full system diagram and layer descriptions.

## Deployment

See [deployment.md](deployment.md) for Docker, Fly.io, and HuggingFace Spaces instructions.

## Runtime Operations Toolkit

The repository now includes portable runtime tooling under `tools/`:

- `tools/cloud_runtime_ctl.py` — governance-aware runtime control CLI (HTTP / UNIX socket / TCP admin transport)
- `tools/niblit_ctl.py` — thin sidecar/runtime wrapper CLI (health/status/federation/topology/compatibility)
- `tools/lib/runtime_client.py` — reusable runtime client library for automation
- `tools/lib/sidecar_client.py` — sidecar client with transport fallback + lineage/replay metadata
- `tools/install_runtime.sh` — portable backend installer (Fly.io, Docker, VPS, ARM, edge devices) with version pinning and checksum verification hooks
- `tools/start_server.sh` — server start/stop/status/restart/smoke utility for operations runbooks

These tools are designed for cloud/server operation and preserve compatibility with existing API routes.

## Runtime profiles

Profiles are stored in `tools/runtime_profiles/` and loaded with:

```bash
source tools/runtime_profiles/profile_loader.sh cloud-server
source tools/runtime_profiles/profile_loader.sh edge-runtime
```

Supported profiles:
- `niblit`
- `cloud-server`
- `termux-local`
- `local-runtime`
- `edge-runtime`
- `degraded-runtime`
- `disconnected-runtime`

## Federation Roadmap (Preparation Phase)

Current implementation is intentionally stubbed (no full federation yet):

- ✅ Node registration interface
- ✅ Cluster discovery interface
- ✅ Capability advertisement
- ✅ Runtime heartbeat interface
- ✅ Governance sync interface
- ✅ Temporal epoch sync interface
- ⬜ Full peer networking protocol
- ⬜ Consensus + trust-weighted governance replication
- ⬜ Multi-node model orchestration

This enables edge/phone/cloud hybrid topology planning without breaking existing deployments.

## Compatibility notes

- All existing provider routes (`hf`, `local`, `kimi`, `claude`) continue to work.
- The `model: "local"` alias from Niblit's `QwenLocalBrain` is still handled.
- Constitutional governance is **strict by default** — set `NIBLIT_CG_STRICT=0` for permissive (log-only) mode during migration.

## Committed-code hygiene

Committed files must not contain absolute personal paths, machine or device
hostnames, tunnel hostnames or account names. Runtime configuration — gateway
origins, allowed hosts, credentials — belongs in the environment or build
configuration, with a documented placeholder in `.env.example`. Tests assert
against those placeholders, never against a real device name. Required settings
have no default and fail closed naming the variable: a default credential that
works is a credential, whatever its binding.

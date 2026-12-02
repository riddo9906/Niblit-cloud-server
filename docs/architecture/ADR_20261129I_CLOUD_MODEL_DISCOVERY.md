# ADR 20261129I — Local GGUF discovery across Cloud launch modes

**Status:** Implemented and source-tested. No Cloud service was restarted.

## Context

Cloud's `Dockerfile` uses the documented Uvicorn module target
`uvicorn app.main:app`. The local GGUF registry was previously adopted only
inside `_run_cli()`. A direct Uvicorn module launch constructs the FastAPI app
through `create_app()` and bypasses `_run_cli()`, leaving the ModelManager
with only `CloudConfig.model_map`. When that map is empty, local GGUF files
were not registered even if the model directory existed.

The Windows development machine now stores its GGUF models in `D:\models`,
while the old fallback path is under the user's profile. The 14B artifact is
registered locally but must not be advertised as runnable until its dedicated
sidecar reports ready.

## Decisions

1. `NIBLIT_GGUF_MODEL_DIR` remains the highest-priority explicit override.
2. If no override is configured and `D:\models` exists, Cloud uses it as the
   Windows local model directory.
3. The historical `Path.home()/llama_migration/models` path remains the
   fallback when the preferred D: directory is absent.
4. `create_app()` adopts local model specs when it constructs its own
   ModelManager. This covers direct `uvicorn app.main:app` launches.
5. `_run_cli()` applies the same adoption helper to the manager supplied by
   CloudRuntime, keeping both supported launch paths consistent.
6. When no configured default model exists, ModelManager selects the model
   whose LocalModelSpec role is `primary`; it does not rely on directory
   enumeration order.
7. The 14B artifact may be registered for metadata and identity inspection,
   but `list_models()` continues to hide it until the 14B sidecar is ready.
   This preserves the distinction between an existing file and a runnable
   inference service.

## Verification

- Cloud local model suite: **13 passed**.
- Cloud app-factory test creates an app through the Uvicorn factory path,
  discovers the local model registry, chooses Qwen2.5 Coder 3B as primary and
  retains per-model runtime context limits.
- Direct factory check on the current machine registered four local model
  artifacts, advertised the three runnable models, selected
  `qwen2.5-coder-3b`, and preserved runtime context limits:
  - Qwen2.5 Coder 3B: 16,384
  - Qwen2.5 Coder 14B: 2,048 (registered, not advertised while sidecar offline)
  - Llama 3.2 1B: 8,192
  - Qwen2.5 0.5B: 4,096

No model was loaded and no service was started or restarted.

## Deployment boundary

The Dockerfile currently launches Uvicorn but does not define a model volume or
install the llama-server executable. A container deployment therefore still
needs an explicit `NIBLIT_GGUF_MODEL_DIR` such as `/models`, a read-only model
volume, and a compatible llama-server binary/runtime image. The Windows D:
preference does not imply that a Linux container can access a host Windows
drive. This deployment contract remains separate work; do not claim the
Dockerfile is a complete native GGUF deployment.

## Next

Define a reproducible Cloud runtime image that includes a pinned llama.cpp
server binary built for the selected backend, an explicit model volume, a
health/readiness contract and model artifact verification. Keep Windows
desktop runtime and container runtime profiles explicit rather than assuming
their paths or GPU backends are interchangeable.

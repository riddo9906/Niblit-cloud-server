# ADR 20261129D — Verifiable GGUF artifact identity

**Status:** Implemented in the Cloud source tree; focused contract tests pass. Live model verification remains pending.

## Context

The Cloud model manager owns the registered local GGUF inventory and the
inference engines that load those artifacts. The existing llama.cpp runtime
already exposed a SHA-256 digest, but it was lazily computed without a
filesystem identity snapshot. The detailed model catalogue did not provide a
bounded, explicit way for Core to request a verified artifact digest.

Hashing every model during ordinary catalogue reads or Chat page loads would
introduce multi-gigabyte I/O and unpredictable latency. A digest must therefore
be opt-in and bound to the exact file identity that was inspected.

## Decisions

1. **Cloud owns artifact identity:** the model manager resolves the registered
   model ID and artifact path. Core does not scan Cloud's filesystem or maintain
   a second authoritative GGUF registry.
2. **Metadata-only by default:** `GET /v1/models/{model_id}/identity` returns
   registration, residency, context limit and runtime options without hashing
   the file. The endpoint does not load or start a model.
3. **Explicit digest verification:** callers must set
   `include_weights_digest=true` to request SHA-256. The file is streamed in
   1 MiB chunks; the complete file is never loaded into memory.
4. **Cache key is file identity:** digest cache keys include canonical path,
   file size, modification timestamp and filesystem file index. Repeated
   requests for the same file identity reuse the cached digest.
5. **TOCTOU protection:** the file is statted before and after hashing. A file
   that changes during the operation is rejected with a conflict result.
6. **Runtime binding:** llama.cpp runtime identity records the file size,
   modification time and file index associated with its cached digest, then
   reports whether the file has changed since digest calculation. The API
   compares runtime and current artifact digests and reports
   `runtime_weights_match`.
7. **No path disclosure:** the response includes only the model filename,
   file size, modification time, digest and allowlisted runtime metadata. It
   does not return absolute model paths, binary paths, process IDs, log paths,
   API keys or task-delegation credentials.
8. **No hidden fallback:** unknown model IDs return 404. Missing or changed
   artifacts produce explicit problem responses. The API never substitutes a
   different model.

## Implementation surface

- `app/inference/artifact_identity.py`: streaming SHA-256, file identity,
  cache and concurrent-change detection.
- `app/inference/router.py`: metadata-only model identity route and explicit
  digest query parameter using the existing mounted Cloud inference router.
- `app/inference/llama_server.py`: digest-associated file identity snapshot
  and post-digest file-change detection.
- `tests/test_model_artifact_identity_api.py`: metadata-only behavior,
  explicit hashing, cache behavior, runtime digest comparison, changed-file
  rehash and unknown-model responses.
- `tests/test_llama_server_artifact_identity.py`: runtime digest snapshot and
  concurrent-file-change rejection.

Core integration:
- `niblit_brain.py`: `model_identity_sync()` client method.
- `modules/cognitive_chat.py`: optional base-checkpoint digest in the native
  Niblit profile.
- `server.py`: `GET /api/models/native?include_weights_digest=true`.

## Verification

Cloud focused suite: **25 passed, 1 skipped**. The skipped test requires a
configured llama-server binary and a real GGUF model for live runtime
integration. All digest tests used small temporary files and fake model
managers.

Core focused suite: **49 passed** across Niblit Chat, Cloud inference bridge
and cognitive model profile tests, including explicit digest propagation.

No model was loaded, no full-size GGUF file was hashed, no inference request was
sent to a live model and no service was started or restarted.

## Operational cost and controls

- A first explicit digest request reads the entire GGUF file sequentially and
  can consume substantial disk I/O.
- Normal model listings and Chat model-profile reads do not compute a digest.
- Subsequent requests reuse the digest only while the file identity tuple
  remains unchanged.
- The cache is in-memory and is rebuilt after Cloud restarts. Persistent
  attestation storage and signed model manifests are future work.

## Remaining acceptance gaps

1. The model catalogue does not yet expose verified GGUF architecture,
   tokenizer identity, chat-template digest, quantization, context metadata
   and runtime binary identity as one signed manifest.
2. Runtime digest verification has only been tested with temporary files and
   mocked model managers; a real model and llama-server integration run remains
   pending.
3. No separate Niblit-trained checkpoint or independent learned weight/bias
   tensors exist yet. This API attests the base GGUF artifact, not a new Niblit
   model trained from scratch.

## Next decision

Create a signed, versioned model manifest that binds the verified GGUF digest,
GGUF metadata, tokenizer and chat template, inference binary/version, runtime
parameters and evaluation report. Propagate that immutable manifest ID through
Core Chat responses, cognition traces, agent tasks and model-selection UI.


## Core service authentication boundary (R35)

The model identity route is protected by `require_core_service_access`.
Loopback calls are allowed for a same-machine desktop/Core deployment. Remote
calls require the separately scoped `NIBLIT_CORE_SERVICE_TOKEN` (minimum 32
characters) configured on Cloud and supplied by Core as
`X-Niblit-Service-Token`. This token is distinct from the trading service
secret; model identity access does not grant trading authority. When no token
is configured, remote access fails closed with a 503 problem response.

Cloud focused suite after this addition: **28 passed, 1 skipped**.


**Verification update:** the expanded Cloud model-artifact and service-auth suite now passes **30 tests, 1 skipped**. The skipped test is the optional live llama-server integration test requiring a configured binary and model.


## Final readiness-contract verification (R36)

Cloud readiness now requires the configured default model ID to be present in
the usable model registry; the previous permissive condition that accepted any
other registered model has been removed. The runtime supervisor uses the
readiness endpoint `/health`, not the liveness endpoint `/healthz`.

Final Cloud focused suite: **28 passed, 1 skipped**. The skipped test remains
the optional live llama-server/model integration test.

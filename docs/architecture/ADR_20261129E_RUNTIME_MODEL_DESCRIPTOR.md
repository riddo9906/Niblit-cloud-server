# ADR 20261129E — Runtime model descriptor without implicit weight hashing

**Status:** Implemented; focused Cloud and Core contract tests pass. Live runtime verification remains pending.

## Context

Cloud owns the authoritative local GGUF registry and model engines. Core's
native Niblit Chat profile needs enough information to describe the exact
registered base model and its configured/loaded runtime. The earlier identity
endpoint exposed only basic registration metadata unless an explicit digest
request was made. Calling the existing full engine identity method to fill
that gap would calculate the model SHA-256 on first access, causing an
unacceptable multi-gigabyte read during ordinary Chat profile rendering.

## Decision

Separate the read-only runtime descriptor from cryptographic artifact
verification.

### Metadata-only request

`GET /v1/models/{model_id}/identity` now returns:

- Registered model ID and Cloud ModelManager ownership.
- Residency state (registered, loaded, resident).
- Safe GGUF file metadata: filename, byte size and modification timestamp.
- Configured context limit and per-model runtime options.
- A bounded runtime descriptor with configured/loaded state.
- If loaded, llama.cpp backend/version, actual engine context size, thread
  count, requested GPU layer count and binary filename.

It does not return absolute paths, process IDs, log paths, credentials or
internal endpoints. It does not hash model weights, load a model, or start a
runtime.

### Runtime descriptor semantics

The runtime reports `requested_gpu_layers`, not "GPU layers active" or "GPU
execution verified". A launch argument is not proof that a particular backend
successfully offloaded layers. Runtime version is reported as unknown when the
binary could not be identified.

Configured runtime options are distinct from values observed on a loaded
engine. The descriptor preserves that distinction.

### Explicit artifact verification

`include_weights_digest=true` retains the prior explicit streaming SHA-256
path. It is separate from ordinary metadata discovery. A runtime digest is
reused only when the file identity snapshot still matches; otherwise the
registered artifact is rehashed and compared.

### Core native profile

Core's `GET /api/models/native` now retrieves Cloud-owned artifact metadata
and runtime facts without requesting a digest. The native model profile no
longer publishes hard-coded temperature, token and context values as though
they were universal runtime parameters. Generation settings are invocation
scoped; effective values must be captured with each generation receipt.

Niblit's Chat model selector now displays the registered base model, verified
context limit when available, and whether Cloud reports it loaded or merely
registered.

## Security and standards alignment

- GGUF metadata is the authoritative file-format metadata source; Niblit does
  not infer architecture or tokenizer details from a filename.
- llama.cpp launch/runtime options are distinguished from measured hardware
  execution.
- Absolute filesystem and process details remain inside the Cloud trust
  boundary.
- The current descriptor is **not a signed attestation**. A future signed
  manifest should use an authenticated attestation envelope and a
  subject/predicate structure aligned with the SLSA/in-toto model. Signing
  requires a defined key owner, rotation, revocation, verification policy and
  secure key storage before it can be trusted.

## Verification

- Cloud focused suite: **27 passed, 1 skipped**.
- Core focused suite: **50 passed** across Chat, model bridge and cognitive
  profile tests.
- UI TypeScript application project: `tsc --noEmit -p tsconfig.app.json`
  completed with exit code 0.
- The Cloud skipped test requires an operator-provided llama-server binary and
  real GGUF model for live integration.
- No model was loaded, no GGUF was hashed during metadata-only requests, no
  service was started or restarted, and no trade was submitted.

## Next acceptance work

1. Create a versioned immutable model manifest that binds the GGUF digest,
   GGUF metadata, tokenizer/chat-template identity, llama.cpp binary digest
   and version, runtime options, evaluation report and provenance.
2. Use a reviewed DSSE/in-toto attestation profile and an operator-controlled
   signing identity only after key management and verification policy are
   implemented.
3. Propagate the immutable manifest ID through every Cloud completion, Core
   Chat response, cognition trace, agent task and audit record.
4. Run a real loaded-model acceptance test and verify the runtime identity
   against the exact registered artifact.
5. Keep model quality/evaluation status separate from artifact integrity:
   a valid digest proves file identity, not that a model is capable, aligned,
   safe or trained by Niblit.


## Per-generation execution receipt (R40)

The Cloud `niblit_model` completion metadata now includes a per-generation
receipt containing the exact executed model ID, safe runtime descriptor, safe
GGUF file metadata and effective request-scoped generation parameters. The
receipt is observational: it does not hash weights, start models or alter
inference. Runtime metadata failures are recorded as partial provenance and do
not fail an otherwise successful chat response. This is not a signed
attestation and does not replace the future immutable model manifest.

Cloud focused generation-identity suite: **15 passed**.

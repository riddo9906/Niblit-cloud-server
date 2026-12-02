# ADR 20261129G — Bounded GGUF metadata inspection

**Status:** Implemented in Cloud; fixture and real-model metadata checks are in progress.

## Context

The native Niblit model profile needs real model architecture, tokenizer,
quantization and chat-template identity. Filename-derived values and the
runtime context limit are not sufficient. GGUF is the registered artifact
format, and its metadata includes architecture-specific context/embedding
dimensions, tokenizer metadata and `tokenizer.chat_template`.

The upstream `gguf-py` reader is the format-aware decoder. Its reader maps the
file and constructs metadata/tensor descriptors; calling a field's
`contents()` on token arrays can materialize large arrays. A preflight is
therefore needed before the official reader sees the file.

## Decision

Cloud pins the upstream `gguf==0.19.0` package and uses its `GGUFReader`
rather than implementing a second full GGUF decoder.

Before the reader is invoked, a bounded structural scanner validates:

- GGUF magic and supported version;
- tensor and key/value counts;
- metadata key/string lengths;
- aggregate metadata bytes;
- aggregate array entries and array element types;
- tensor name lengths and dimension counts;
- file-size bounds and truncation.

The scanner reads the header, key/value metadata and tensor descriptors only.
It never seeks into or reads tensor payloads. After preflight, the official
reader decodes metadata and tensor descriptors. The implementation does not
call `contents()` on token or merge arrays; it reads their entry counts only.

The output is a versioned `niblit.gguf-metadata/1` record containing:

- GGUF version, file type and quantization version;
- architecture, name, license/source metadata where present;
- model context, embedding length, layer count, feed-forward size and
  attention dimensions where present;
- tokenizer model, vocabulary/merge counts and special token IDs;
- SHA-256 of the embedded chat template (template content is not exposed);
- tensor count, tensor element count and tensor storage-type histogram.

The parser never infers missing metadata. Optional fields remain null.

Metadata results are cached by canonical registered path, file size,
modification timestamp and file index. A pre/post file-identity comparison
rejects mutation during inspection. The metadata cache is not a cryptographic
identity claim; explicit artifact SHA-256 verification remains separate.

The model identity endpoint returns `gguf_metadata_status`, safe metadata and
a safe error code. A metadata parse failure does not silently substitute a
model or hash weights.

## Security/resource limits

- Maximum artifact size: 128 GiB.
- Maximum metadata fields: 50,000.
- Maximum tensors: 500,000.
- Maximum single metadata string/key: 256 KiB / 4 KiB.
- Maximum aggregate metadata/descriptor bytes: 64 MiB.
- Maximum aggregate array entries: 2,000,000.
- Maximum tensor dimensions: 8.
- The parser uses the registered ModelManager path only; callers cannot supply
  arbitrary filesystem paths.
- Absolute paths, tensor payloads, raw tokenizer vocabulary and full chat
  templates are not returned by the API.

## Verification

- Synthetic GGUF fixtures cover metadata extraction, cache invalidation,
  malformed magic, file-size limits and hostile array lengths rejected before
  the official reader.
- The real local Qwen 0.5B, 3B and 14B GGUF files were inspected using metadata
  and tensor descriptors only. No model was loaded and no weight digest was
  calculated.
- Cloud API contract tests verify metadata is returned without requesting a
  weight digest.

## Remaining

1. Bind parsed metadata to a verified GGUF SHA-256 in the immutable model
   manifest.
2. Parse and attest tokenizer/chat-template and inference-binary identity.
3. Add evaluation reports and provenance to the model manifest.
4. Sign the manifest only after the signer/key lifecycle and verifier policy
   are implemented.

## References

- GGUF file format: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Upstream reader package: https://pypi.org/project/gguf/0.19.0/
- llama.cpp server/runtime: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md


## Dependency provenance note

Cloud pins `gguf==0.19.0`. The downloaded PyPI wheel was independently
hashed and matched the PyPI-published SHA-256:
`70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd`.
PyPI currently reports no publisher provenance attestation for this release.
The version and hash are recorded in `requirements.txt`, but a full
hash-enforced transitive dependency lock and trusted internal artifact mirror
remain future supply-chain hardening work.

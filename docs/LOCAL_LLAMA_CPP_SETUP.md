# Local llama.cpp and Ollama setup for Niblit

The local model inference layer lives in Niblit Core on the existing port 8801
under `/v1/local-inference` and uses two backends on existing loopback ports:

| Backend | Endpoint | Notes |
| --- | --- | --- |
| llama.cpp Vulkan/CPU | `127.0.0.1:8766` (qwen2.5-coder-3b), `127.0.0.1:8775` (alias) | Official OpenAI-compatible `/v1/chat/completions`, `/v1/models`, `/health` |
| Ollama | `127.0.0.1:11435` | Official native `/api/chat`, `/api/tags`, `/api/version` |

Port `11434` on this PC is Docker Model Runner (version 0.1.0, docker.io
models), not native Ollama. Do not point the layer or bfg at 11434.

See `D:/NiblitAIOS/repositories/Niblit/docs/LOCAL_INFERENCE_LAYER.md` for the
contract (`niblit.inference-harness/1`), error codes, SSE events, security
wiring and configuration.

## Runtime build in use

- Source: `D:/NiblitAIOS/toolchains/llama.cpp` (revision `dd7cad719`, build
  `9205 (dd7cad719)`, MSVC 19.44, cpu + vulkan).
- Binary: `D:/NiblitAIOS/toolchains/llama.cpp/build/bin/Release/llama-server.exe`
  (SHA-256 `fc0e4cb4...72f3`), matched by
  `config/llama-runtime.windows.json`.
- Device: `Vulkan0: Radeon RX 580 Series (8192 MiB)`.
- Official latest at 2026-12-17: stable `v1.1.1` (nightly b12977), latest
  nightly `b13368`. An update is available but was not applied.

## Update path with rollback (after approval)

1. Back up `D:/NiblitAIOS/toolchains/llama.cpp/build/bin/Release` and
   `config/llama-runtime.windows.json`.
2. Download the official `llama-b<tag>-bin-win-vulkan-x64.zip` from the
   GitHub release, verify its digest, and extract to a staging folder.
3. Probe `llama-server.exe --list-devices` (must show Vulkan0 RX 580), start on
   a test port with `--host 127.0.0.1`, check `/health` and one chat request.
4. Swap binaries, update the manifest hashes/version, restart on the existing
   port.
5. Rollback: restore the backed-up folder and manifest, then restart the old
   `llama-server.exe`.

Ollama 0.40.23 (SHA-256 `b91248a9...f393c8`) is ahead of stable v0.40.21; no
update. Rollback if ever needed: official v0.40.21 Windows zip with digest
`fa72024c...`.

## Environment

`NIBLIT_LLAMACPP_URLS`, `NIBLIT_OLLAMA_URL`, `NIBLIT_LOCAL_INFERENCE_BACKEND`,
`NIBLIT_LOCAL_INFERENCE_PREFER`, `NIBLIT_LOCAL_INFERENCE_TIMEOUT`,
`NIBLIT_LLAMA_RUNTIME_MANIFEST`.

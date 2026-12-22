# ADR: Native Windows llama.cpp runtime contract

Date: 2026-11-30
Status: Implemented in source; runtime acceptance pending.

> Updated 2026-12-17: the managed llama.cpp source/build tree is now `D:\NiblitAIOS\toolchains\llama.cpp` as recorded in `config/llama-runtime.windows.json`; the path below is the original ADR path.

## Decision
Niblit Cloud uses the existing llama.cpp source/build tree at
`C:\Users\Riyaad\llama_migration\llama.cpp`. It does not use a Docker
llama.cpp image or a second downloaded/built llama.cpp runtime.

The managed executable is
`build\bin\Release\llama-server.exe`. Cloud supervises it as a child process,
binds it to loopback, waits for model readiness, and records its identity.
GGUF model files are discovered from `D:\models`.

## Observed build identity
- llama.cpp reports version `9205 (dd7cad719)`.
- Git source HEAD: `dd7cad7197f991b18ded6aca46ff095972b95318`.
- Source worktree was dirty at inspection; this is not a reproducible clean-source build.
- Visual Studio 2022 generator, Release configuration, MSVC 19.44.35228.0.
- CMake: `GGML_VULKAN=ON`, `GGML_CUDA=OFF`, `GGML_NATIVE=ON`.
- Runtime reports `Vulkan0: Radeon RX 580 Series`, 8192 MiB total.
- Executable and runtime DLL SHA-256 values are recorded in
  `config/llama-runtime.windows.json`.

## Runtime controls
- `NIBLIT_DEPLOYMENT_PROFILE=native-windows-vulkan` is fail-closed.
- Cloud validates build descriptor, executable path/hash/version and current
  Vulkan device enumeration before accepting this profile.
- Model-specific GPU layer settings remain in the model registry. A requested
  layer count is not proof of actual GPU offload; server logs are required.
- Model files remain in `D:\models`; manifests and logs live outside that store.
- The model manifest is content-addressed and unsigned. A digest proves
  integrity relative to content, not publisher authenticity.

## Acceptance gates
1. Unit tests for profile validation, device probing and binary identity.
2. Cloud starts from its normal Windows/Python deployment entrypoint.
3. A selected model loads using this exact executable and reports readiness.
4. Server logs demonstrate Vulkan layer offload for the selected model.
5. A generation response carries a verified immutable manifest ID.
6. Clean reproducible builds and signed attestations remain future work.

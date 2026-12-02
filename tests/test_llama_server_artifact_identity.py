from __future__ import annotations

import hashlib

from app.inference import llama_server


def test_runtime_identity_binds_digest_to_gguf_file_snapshot(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    binary = tmp_path / "llama-server.exe"
    model.write_bytes(b"GGUF" + b"weights" * 128)
    binary.write_bytes(b"test binary")
    monkeypatch.setattr(llama_server, "resolve_server_binary", lambda: binary)

    runtime = llama_server.LlamaServerRuntime(
        str(model), n_ctx=4096, n_threads=4, runtime_options={"n_gpu_layers": 0}
    )
    identity = runtime.identity()
    expected = hashlib.sha256(model.read_bytes()).hexdigest()

    assert identity["weights_sha256"] == expected
    assert identity["weights_file_identity"]["file_size_bytes"] == model.stat().st_size
    assert identity["weights_file_unchanged_since_digest"] is True

    model.write_bytes(model.read_bytes() + b"changed")
    changed = runtime.identity()
    assert changed["weights_sha256"] == expected
    assert changed["weights_file_unchanged_since_digest"] is False


def test_runtime_refuses_digest_when_file_changes_during_hash(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    binary = tmp_path / "llama-server.exe"
    model.write_bytes(b"GGUF" + b"weights" * 64)
    binary.write_bytes(b"test binary")
    monkeypatch.setattr(llama_server, "resolve_server_binary", lambda: binary)

    runtime = llama_server.LlamaServerRuntime(str(model), n_ctx=4096, n_threads=4)
    def mutate_during_hash(path):
        model.write_bytes(model.read_bytes() + b"mutated")
        return "0" * 64
    monkeypatch.setattr(llama_server, "_sha256_file", mutate_during_hash)

    assert runtime.weights_sha256() == ""
    assert runtime._weights_file_identity is None



def test_runtime_descriptor_reports_configuration_without_hashing_weights(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    binary = tmp_path / "llama-server.exe"
    model.write_bytes(b"GGUF" + b"weights" * 64)
    binary.write_bytes(b"test binary")
    monkeypatch.setattr(llama_server, "resolve_server_binary", lambda: binary)

    runtime = llama_server.LlamaServerRuntime(
        str(model), n_ctx=4096, n_threads=6, runtime_options={"n_gpu_layers": -1}
    )
    monkeypatch.setattr(runtime, "weights_sha256", lambda: (_ for _ in ()).throw(
        AssertionError("runtime descriptor must not hash model weights")
    ))
    descriptor = runtime.runtime_descriptor()
    assert descriptor["backend"] == "llama.cpp/llama-server"
    assert descriptor["running"] is False
    assert descriptor["context_size"] == 4096
    assert descriptor["threads"] == 6
    assert descriptor["requested_gpu_layers"] == -1
    assert descriptor["binary_file"] == "llama-server.exe"
    assert "model_path" not in descriptor
    assert "pid" not in descriptor

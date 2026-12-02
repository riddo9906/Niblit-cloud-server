from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.inference import model_manifest


def _runtime_identity(model: Path, binary: Path) -> dict:
    stat = model.stat()
    return {
        "binary": str(binary),
        "runtime_version": "test-llama-server",
        "weights_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "weights_file_identity": {
            "file_size_bytes": stat.st_size,
            "file_mtime_ns": stat.st_mtime_ns,
            "file_index": getattr(stat, "st_ino", 0),
        },
        "weights_file_unchanged_since_digest": True,
        "n_ctx": 2048,
        "n_threads": 4,
        "n_gpu_layers": 0,
    }


def _patch_artifact_reader(monkeypatch):
    def inspect(path, *, include_sha256=False):
        candidate = Path(path)
        stat = candidate.stat()
        return {
            "file_name": candidate.name,
            "file_size_bytes": stat.st_size,
            "file_mtime_ns": stat.st_mtime_ns,
            "file_index": getattr(stat, "st_ino", 0),
            "sha256": hashlib.sha256(candidate.read_bytes()).hexdigest() if include_sha256 else None,
            "digest_status": "verified" if include_sha256 else "not_requested",
        }

    monkeypatch.setattr(model_manifest, "inspect_gguf_artifact", inspect)
    monkeypatch.setattr(
        model_manifest,
        "inspect_gguf_metadata",
        lambda _path: {
            "schema": "niblit.gguf-metadata/1",
            "model": {"architecture": "qwen2"},
            "tokenizer": {"chat_template_sha256": "b" * 64},
        },
    )


def test_model_manifest_is_content_addressed_and_create_only(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    binary = tmp_path / "llama-server"
    model.write_bytes(b"GGUF-fixture-weights")
    binary.write_bytes(b"runtime-binary")
    manifest_dir = tmp_path / "manifests"
    monkeypatch.setenv("NIBLIT_MODEL_MANIFEST_DIR", str(manifest_dir))
    _patch_artifact_reader(monkeypatch)
    identity = _runtime_identity(model, binary)
    build = {
        "schema": "niblit.llama-runtime-build/1",
        "build_backend": "cpu",
        "compiled_backends": ["cpu"],
        "platform_manifest_digest": "sha256:" + "a" * 64,
        "source_revision": "f" * 40,
    }

    first = model_manifest.create_model_manifest(
        model_id="qwen2.5-coder-3b",
        model_path=model,
        runtime_identity=identity,
        runtime_options={"gpu_backend": "cpu", "n_gpu_layers": 0},
        runtime_build=build,
        deployment_profile="container-cpu",
    )
    second = model_manifest.create_model_manifest(
        model_id="qwen2.5-coder-3b",
        model_path=model,
        runtime_identity=identity,
        runtime_options={"n_gpu_layers": 0, "gpu_backend": "cpu"},
        runtime_build=build,
        deployment_profile="container-cpu",
    )

    assert first["manifest_id"] == second["manifest_id"]
    assert model_manifest.verify_model_manifest(first)
    assert first["integrity_status"] == "content-addressed"
    assert first["trust_status"] == "unsigned"
    assert first["model"]["sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert first["runtime"]["binary"]["sha256"] == hashlib.sha256(binary.read_bytes()).hexdigest()
    assert first["runtime"]["build"]["source_revision"] == "f" * 40
    stored = model_manifest.read_model_manifest(first["manifest_id"])
    assert stored == first
    assert len(list(manifest_dir.glob("*.json"))) == 1


def test_model_manifest_verification_detects_tampering(tmp_path, monkeypatch):
    model = tmp_path / "model.gguf"
    binary = tmp_path / "llama-server"
    model.write_bytes(b"GGUF-fixture")
    binary.write_bytes(b"runtime")
    monkeypatch.setenv("NIBLIT_MODEL_MANIFEST_DIR", str(tmp_path / "manifests"))
    _patch_artifact_reader(monkeypatch)
    manifest = model_manifest.create_model_manifest(
        model_id="test-model",
        model_path=model,
        runtime_identity=_runtime_identity(model, binary),
        runtime_build={"schema": "niblit.llama-runtime-build/1", "build_backend": "cpu"},
    )
    path = model_manifest.manifest_directory() / (manifest["manifest_id"].split(":")[1] + ".json")
    path.chmod(0o644)
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["runtime"]["runtime_version"] = "substituted"
    path.write_text(json.dumps(changed), encoding="utf-8")

    assert not model_manifest.verify_model_manifest(changed)
    with pytest.raises(model_manifest.ModelManifestError, match="integrity"):
        model_manifest.read_model_manifest(manifest["manifest_id"])


def test_manifest_id_is_sensitive_to_runtime_and_model_identity():
    left = {"schema": "example", "model": {"id": "a"}, "runtime": {"version": "1"}}
    reordered = {"runtime": {"version": "1"}, "model": {"id": "a"}, "schema": "example"}
    changed = {"schema": "example", "model": {"id": "a"}, "runtime": {"version": "2"}}

    assert model_manifest.canonical_json_bytes(left) == model_manifest.canonical_json_bytes(reordered)
    assert hashlib.sha256(model_manifest.canonical_json_bytes(left)).digest() != hashlib.sha256(
        model_manifest.canonical_json_bytes(changed)
    ).digest()

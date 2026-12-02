from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import create_app


class FakeModelManager:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.identity_calls = 0
        self.model_ids = ["qwen2.5-coder-3b"]
        self.default_model_id = "qwen2.5-coder-3b"
        self.runtime_digest: str | None = None
        self.runtime_file_identity: dict[str, int] | None = None
        self.runtime_unchanged = False

    def list_models(self):
        return [{"id": model_id, "object": "model"} for model_id in self.model_ids]

    def list_models_detailed(self):
        return [{"id": "qwen2.5-coder-3b", "object": "model", "loaded": False}]

    def get_default_model_info(self):
        return {"model_id": self.default_model_id}

    def model_residency_info(self, model_id: str):
        return {
            "available": model_id == "qwen2.5-coder-3b",
            "loaded": False,
            "resident": False,
            "last_used": None,
        }

    def model_context_limit(self, model_id: str):
        return 8192

    def runtime_options_for_model(self, model_id: str):
        return {"n_threads": 4, "n_gpu_layers": -1}

    def model_artifact_path(self, model_id: str):
        return str(self.model_path) if model_id == "qwen2.5-coder-3b" else None

    def runtime_descriptor(self, model_id: str):
        return {
            "registered": model_id == "qwen2.5-coder-3b",
            "loaded": False,
            "context_limit": 8192,
            "configured_options": {"n_threads": 4, "n_gpu_layers": -1},
            "configured_threads": 4,
            "engine": None,
        }

    def engine_identity(self, model_id: str):
        self.identity_calls += 1
        result = {
            "model_id": model_id,
            "registered": True,
            "loaded": False,
            "model_path": str(self.model_path),
        }
        if self.runtime_digest:
            result.update(
                weights_sha256=self.runtime_digest,
                weights_file_identity=self.runtime_file_identity or {},
                weights_file_unchanged_since_digest=self.runtime_unchanged,
                backend="llama.cpp/llama-server",
                runtime_version="test-build",
                running=True,
                model_file=self.model_path.name,
                n_ctx=8192,
                n_threads=4,
                n_gpu_layers=-1,
            )
        return result


def make_client(tmp_path: Path):
    model_path = tmp_path / "tiny-test.gguf"
    model_path.write_bytes(b"GGUF" + b"niblit-model-artifact-test" * 32)
    manager = FakeModelManager(model_path)
    config = SimpleNamespace(
        model_map={"qwen2.5-coder-3b": str(model_path)},
        default_model="qwen2.5-coder-3b",
    )
    app = create_app(model_manager=manager, config=config)
    return TestClient(app), manager, model_path


def test_model_identity_metadata_is_read_only_and_does_not_hash_by_default(tmp_path):
    client, manager, _path = make_client(tmp_path)
    response = client.get("/v1/models/qwen2.5-coder-3b/identity")
    assert response.status_code == 200
    payload = response.json()
    assert payload["schema"] == "niblit.model-artifact/1"
    assert payload["registered"] is True
    assert payload["residency"]["loaded"] is False
    assert payload["context_limit"] == 8192
    assert payload["artifact"]["digest_status"] == "not_requested"
    assert payload["artifact"]["sha256"] is None
    assert payload["artifact"]["file_name"] == "tiny-test.gguf"
    assert payload["artifact"]["file_size_bytes"] > 0
    assert payload["runtime_descriptor"]["loaded"] is False
    assert payload["runtime_descriptor"]["context_limit"] == 8192
    assert str(manager.model_path) not in response.text
    assert manager.identity_calls == 0


def test_model_identity_explicit_digest_is_correct_and_cached(tmp_path):
    client, manager, path = make_client(tmp_path)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()

    first = client.get("/v1/models/qwen2.5-coder-3b/identity?include_weights_digest=true")
    second = client.get("/v1/models/qwen2.5-coder-3b/identity?include_weights_digest=true")

    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["artifact"]["sha256"] == expected
    assert first.json()["artifact"]["digest_status"] == "verified"
    assert first.json()["artifact"]["digest_cached"] is False
    assert second.json()["artifact"]["sha256"] == expected
    assert second.json()["artifact"]["digest_cached"] is True
    assert str(path) not in first.text
    assert manager.identity_calls == 2


def test_model_identity_reuses_runtime_digest_only_when_file_identity_matches(tmp_path):
    client, manager, path = make_client(tmp_path)
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manager.runtime_digest = digest
    manager.runtime_file_identity = {
        "file_size_bytes": stat.st_size,
        "file_mtime_ns": stat.st_mtime_ns,
        "file_index": getattr(stat, "st_ino", 0),
    }
    manager.runtime_unchanged = True

    response = client.get("/v1/models/qwen2.5-coder-3b/identity?include_weights_digest=true")
    assert response.status_code == 200
    payload = response.json()
    assert payload["artifact"]["sha256"] == digest
    assert payload["artifact"]["digest_status"] == "verified_runtime_identity"
    assert payload["runtime_weights_match"] is True
    assert payload["runtime"]["runtime_version"] == "test-build"


def test_model_identity_rehashes_when_loaded_weights_file_changed(tmp_path):
    client, manager, path = make_client(tmp_path)
    stat = path.stat()
    old_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manager.runtime_digest = old_digest
    manager.runtime_file_identity = {
        "file_size_bytes": stat.st_size,
        "file_mtime_ns": stat.st_mtime_ns,
        "file_index": getattr(stat, "st_ino", 0),
    }
    manager.runtime_unchanged = True
    path.write_bytes(path.read_bytes() + b"changed")
    expected_new = hashlib.sha256(path.read_bytes()).hexdigest()

    response = client.get("/v1/models/qwen2.5-coder-3b/identity?include_weights_digest=true")
    assert response.status_code == 200
    payload = response.json()
    assert payload["artifact"]["sha256"] == expected_new
    assert payload["runtime_weights_match"] is False


def test_model_identity_unknown_model_is_404(tmp_path):
    client, _manager, _path = make_client(tmp_path)
    response = client.get("/v1/models/not-registered/identity?include_weights_digest=true")
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/problem+json")


def test_cloud_readiness_requires_configured_default_model_to_be_registered(tmp_path):
    client, manager, _path = make_client(tmp_path)
    manager.default_model_id = "not-registered"
    response = client.get("/health")
    assert response.status_code == 503
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["inference_ready"] is False
    assert payload["reason"] == "default_model_unavailable"
    assert payload["models"] == ["qwen2.5-coder-3b"]


def test_model_identity_includes_parsed_gguf_metadata_without_weight_hashing(tmp_path):
    import numpy as np
    from gguf import GGUFWriter
    from gguf.constants import LlamaFileType

    client, manager, _path = make_client(tmp_path)
    path = tmp_path / "registered-qwen.gguf"
    writer = GGUFWriter(str(path), "qwen2")
    writer.add_name("registered-qwen-test")
    writer.add_context_length(4096)
    writer.add_embedding_length(8)
    writer.add_block_count(2)
    writer.add_file_type(LlamaFileType.MOSTLY_Q4_K_M)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(["<unk>", "hello"])
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_chat_template("{{ messages }}")
    writer.add_tensor("token_embd.weight", np.ones((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    manager.model_path = path

    response = client.get("/v1/models/qwen2.5-coder-3b/identity")
    assert response.status_code == 200
    payload = response.json()
    assert payload["gguf_metadata_status"] == "observed"
    assert payload["gguf_metadata"]["model"]["architecture"] == "qwen2"
    assert payload["gguf_metadata"]["model"]["name"] == "registered-qwen-test"
    assert payload["gguf_metadata"]["format"]["file_type"] == "MOSTLY_Q4_K_M"
    assert payload["gguf_metadata"]["tokenizer"]["vocabulary_entries"] == 2
    assert payload["artifact"]["sha256"] is None
    assert manager.identity_calls == 0

"""Content-addressed, immutable model/runtime manifests.

A manifest binds one GGUF artifact and its parsed metadata to the exact
llama-server executable, deployment build identity and effective runtime
configuration. It is unsigned: content addressing detects modification but
does not establish publisher identity or trusted provenance.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from app.inference.artifact_identity import inspect_gguf_artifact
from app.inference.gguf_metadata import inspect_gguf_metadata

SCHEMA = "niblit.model-manifest/1"
_RUNTIME_BUILD_SCHEMA = "niblit.llama-runtime-build/1"
_MANIFEST_ID = re.compile(r"^sha256:[0-9a-f]{64}$")


class ModelManifestError(RuntimeError):
    """A model manifest could not be created or verified."""


def canonical_json_bytes(value: dict[str, Any]) -> bytes:
    """Stable UTF-8 serialization used for content identity."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ModelManifestError("manifest_payload_not_canonicalizable") from exc


def manifest_directory() -> Path:
    configured = (os.getenv("NIBLIT_MODEL_MANIFEST_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    storage = (os.getenv("NIBLIT_STORAGE_ROOT") or "").strip()
    root = Path(storage).expanduser() if storage else Path.home() / ".niblit"
    return root / "manifests"


def load_runtime_build_manifest(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    configured = str(path or os.getenv("NIBLIT_LLAMA_RUNTIME_MANIFEST") or "").strip()
    if not configured and os.getenv("NIBLIT_DEPLOYMENT_PROFILE", "").strip().lower() == "native-windows-vulkan":
        configured = str(Path(__file__).resolve().parents[2] / "config" / "llama-runtime.windows.json")
    if not configured:
        return {}
    candidate = Path(configured).expanduser()
    try:
        if candidate.stat().st_size > 64 * 1024:
            raise ModelManifestError("runtime_build_manifest_too_large")
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except ModelManifestError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ModelManifestError("runtime_build_manifest_unavailable") from None
    if not isinstance(value, dict) or value.get("schema") != _RUNTIME_BUILD_SCHEMA:
        raise ModelManifestError("runtime_build_manifest_schema_invalid")
    return value


def _file_sha256(path: Path) -> tuple[str, int]:
    try:
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        after = path.stat()
    except OSError:
        raise ModelManifestError("runtime_binary_unavailable") from None
    before_id = (int(before.st_size), int(before.st_mtime_ns), int(getattr(before, "st_ino", 0)))
    after_id = (int(after.st_size), int(after.st_mtime_ns), int(getattr(after, "st_ino", 0)))
    if before_id != after_id:
        raise ModelManifestError("runtime_binary_changed_during_digest")
    return digest.hexdigest(), int(after.st_size)


def _write_immutable(path: Path, content: bytes) -> None:
    """Atomically publish a content-addressed file without replacing an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".manifest-", suffix=".tmp", dir=str(path.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary, 0o444)
        except OSError:
            pass
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = path.read_bytes()
            if existing != content:
                raise ModelManifestError("content_address_collision_or_manifest_tampering")
        except OSError:
            # Filesystems without hard-link support still get create-only
            # publication via O_EXCL; an existing target is never overwritten.
            try:
                target_fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ModelManifestError("content_address_collision_or_manifest_tampering")
            else:
                with os.fdopen(target_fd, "wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
        try:
            os.chmod(path, 0o444)
        except OSError:
            pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def create_model_manifest(
    *,
    model_id: str,
    model_path: str | os.PathLike[str],
    runtime_identity: dict[str, Any],
    runtime_options: dict[str, Any] | None = None,
    runtime_build: dict[str, Any] | None = None,
    deployment_profile: str = "",
) -> dict[str, Any]:
    """Bind and immutably persist the loaded model/runtime pair."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ModelManifestError("model_id_required")
    artifact_path = Path(model_path).expanduser().resolve(strict=True)
    if not artifact_path.is_file() or artifact_path.suffix.lower() != ".gguf":
        raise ModelManifestError("registered_artifact_not_gguf")

    # LlamaServerRuntime already computes the full GGUF digest while the
    # model is loaded and records a before/after file-identity snapshot. Reuse
    # that verified digest instead of reading multi-gigabyte model weights a
    # second time during manifest publication.
    artifact = inspect_gguf_artifact(artifact_path, include_sha256=False)
    runtime_digest = str(runtime_identity.get("weights_sha256") or "")
    runtime_snapshot = runtime_identity.get("weights_file_identity") or {}
    snapshot_matches = (
        bool(runtime_digest)
        and runtime_snapshot.get("file_size_bytes") == artifact["file_size_bytes"]
        and runtime_snapshot.get("file_mtime_ns") == artifact["file_mtime_ns"]
        and runtime_snapshot.get("file_index") == artifact.get("file_index")
        and bool(runtime_identity.get("weights_file_unchanged_since_digest"))
    )
    if not snapshot_matches:
        raise ModelManifestError("runtime_weights_snapshot_mismatch")
    artifact["sha256"] = runtime_digest

    binary_value = runtime_identity.get("binary")
    if not isinstance(binary_value, str) or not binary_value:
        raise ModelManifestError("runtime_binary_identity_missing")
    binary_path = Path(binary_value).expanduser().resolve(strict=True)
    binary_sha256, binary_size = _file_sha256(binary_path)

    metadata = inspect_gguf_metadata(artifact_path)
    build = dict(runtime_build or {})
    if not build:
        build = load_runtime_build_manifest()
    profile = (deployment_profile or os.getenv("NIBLIT_DEPLOYMENT_PROFILE") or "native-unspecified").strip()

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "integrity_status": "content-addressed",
        "trust_status": "unsigned",
        "model": {
            "model_id": model_id,
            "file_name": artifact["file_name"],
            "file_size_bytes": artifact["file_size_bytes"],
            "sha256": artifact["sha256"],
            "gguf_metadata": metadata,
        },
        "runtime": {
            "engine": "llama.cpp/llama-server",
            "runtime_version": str(runtime_identity.get("runtime_version") or "unknown"),
            "observed_device_probe": str(runtime_identity.get("device_probe") or ""),
            "binary": {
                "file_name": binary_path.name,
                "file_size_bytes": binary_size,
                "sha256": binary_sha256,
            },
            "build": build,
            "deployment_profile": profile,
            "effective_configuration": {
                "context_size": runtime_identity.get("n_ctx"),
                "threads": runtime_identity.get("n_threads"),
                "requested_gpu_layers": runtime_identity.get("n_gpu_layers"),
                "options": dict(runtime_options or {}),
            },
        },
    }
    digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    manifest_id = f"sha256:{digest}"
    manifest = {**payload, "manifest_id": manifest_id}
    encoded = canonical_json_bytes(manifest) + b"\n"
    destination = manifest_directory() / f"{digest}.json"
    _write_immutable(destination, encoded)
    return manifest


def verify_model_manifest(value: dict[str, Any]) -> bool:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        return False
    manifest_id = value.get("manifest_id")
    if not isinstance(manifest_id, str) or not _MANIFEST_ID.fullmatch(manifest_id):
        return False
    payload = {key: item for key, item in value.items() if key != "manifest_id"}
    actual = "sha256:" + hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return actual == manifest_id


def read_model_manifest(manifest_id: str) -> dict[str, Any]:
    if not isinstance(manifest_id, str) or not _MANIFEST_ID.fullmatch(manifest_id):
        raise ModelManifestError("manifest_id_invalid")
    candidate = manifest_directory() / f"{manifest_id.split(':', 1)[1]}.json"
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ModelManifestError("manifest_not_found_or_invalid") from None
    if not verify_model_manifest(value) or value.get("manifest_id") != manifest_id:
        raise ModelManifestError("manifest_integrity_verification_failed")
    return value


__all__ = [
    "ModelManifestError",
    "canonical_json_bytes",
    "create_model_manifest",
    "load_runtime_build_manifest",
    "manifest_directory",
    "read_model_manifest",
    "verify_model_manifest",
]

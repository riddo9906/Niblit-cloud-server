"""Read-only, bounded-memory GGUF artifact identity.

Digesting is opt-in because GGUF files may be many gigabytes. Results are
cached by canonical path and filesystem identity (size, mtime and file index).
A file that changes during hashing is rejected rather than assigned a digest.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
from typing import Any

_CACHE_LOCK = threading.Lock()
_DIGEST_CACHE: dict[tuple[str, int, int, int], str] = {}
_CACHE_LIMIT = 32
_CHUNK_BYTES = 1024 * 1024


class ArtifactChangedError(RuntimeError):
    """The file changed while its digest was being computed."""


def _signature(stat_result: os.stat_result) -> tuple[int, int, int]:
    return (
        int(stat_result.st_size),
        int(getattr(stat_result, "st_mtime_ns", int(stat_result.st_mtime * 1e9))),
        int(getattr(stat_result, "st_ino", 0)),
    )


def inspect_gguf_artifact(path: str | os.PathLike[str], *, include_sha256: bool = False) -> dict[str, Any]:
    """Return a safe file identity; compute SHA-256 only on explicit request."""
    candidate = Path(path).expanduser().resolve(strict=True)
    if not candidate.is_file() or candidate.suffix.lower() != ".gguf":
        raise FileNotFoundError("registered model path is not a GGUF file")
    before = candidate.stat()
    signature = _signature(before)
    key = (str(candidate), *signature)
    digest: str | None = None
    cached = False

    if include_sha256:
        with _CACHE_LOCK:
            digest = _DIGEST_CACHE.get(key)
            if digest is not None:
                cached = True
            else:
                hasher = hashlib.sha256()
                with candidate.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(_CHUNK_BYTES), b""):
                        hasher.update(chunk)
                after = candidate.stat()
                if _signature(after) != signature:
                    raise ArtifactChangedError("GGUF file changed during SHA-256 verification")
                digest = hasher.hexdigest()
                _DIGEST_CACHE[key] = digest
                while len(_DIGEST_CACHE) > _CACHE_LIMIT:
                    _DIGEST_CACHE.pop(next(iter(_DIGEST_CACHE)))

    return {
        "file_name": candidate.name,
        "file_size_bytes": int(before.st_size),
        "file_mtime_ns": signature[1],
        "file_index": signature[2],
        "digest_algorithm": "sha256",
        "sha256": digest,
        "digest_status": "verified" if digest else "not_requested",
        "digest_cached": cached,
    }


__all__ = ["ArtifactChangedError", "inspect_gguf_artifact"]

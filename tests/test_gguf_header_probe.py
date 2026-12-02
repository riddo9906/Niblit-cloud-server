"""Bounded GGUF header probe used to verify a discovered local artifact.

``app/local_models.py`` derives its catalogue from filenames alone, which is
what keeps discovery fast and independent of file contents. This probe is the
opt-in second step: it reads only the magic and version bytes so a caller can
demote a truncated download without a full metadata parse.
"""

from __future__ import annotations

import pytest

from app.inference.gguf_metadata import (
    GGUF_HEADER_BYTES,
    probe_gguf_header,
)


def write_gguf(path, *, version: int = 3, payload: bytes = b"\x00" * 16):
    path.write_bytes(b"GGUF" + int(version).to_bytes(4, "little") + payload)
    return path


@pytest.mark.parametrize("version", [2, 3])
def test_probe_accepts_every_supported_version(tmp_path, version):
    artifact = write_gguf(tmp_path / f"model-v{version}.gguf", version=version)

    result = probe_gguf_header(artifact)

    assert result["contract"] == "niblit.gguf-header/1"
    assert result["ok"] is True
    assert result["reason"] == f"gguf_v{version}"
    assert result["version"] == version
    assert result["magic"] == "GGUF"
    assert result["size_bytes"] > 0


def test_probe_rejects_a_renamed_file(tmp_path):
    artifact = tmp_path / "pretend.gguf"
    artifact.write_bytes(b"NOPE" + (3).to_bytes(4, "little") + b"\x00" * 8)

    result = probe_gguf_header(artifact)

    assert result["ok"] is False
    assert result["reason"] == "gguf_magic_invalid"
    assert result["magic"] == "NOPE"


@pytest.mark.parametrize("size", [0, 3, 7])
def test_probe_rejects_a_truncated_download(tmp_path, size):
    artifact = tmp_path / "partial.gguf"
    artifact.write_bytes(b"GGUF"[: min(size, 4)] + b"\x00" * max(0, size - 4))

    result = probe_gguf_header(artifact)

    assert result["ok"] is False
    assert result["reason"] == "artifact_truncated"


def test_probe_rejects_an_unsupported_version(tmp_path):
    artifact = write_gguf(tmp_path / "future.gguf", version=99)

    result = probe_gguf_header(artifact)

    assert result["ok"] is False
    assert result["reason"] == "gguf_version_unsupported"
    assert result["version"] == 99


def test_probe_reports_a_missing_artifact(tmp_path):
    result = probe_gguf_header(tmp_path / "absent.gguf")

    assert result["ok"] is False
    assert result["reason"] == "artifact_unavailable"


def test_probe_reports_a_directory_without_raising(tmp_path):
    result = probe_gguf_header(tmp_path)

    assert result["ok"] is False
    assert result["reason"] == "artifact_not_a_file"


def test_probe_reads_only_the_header(tmp_path):
    artifact = write_gguf(tmp_path / "large.gguf", payload=b"\xff" * 65536)

    result = probe_gguf_header(artifact)

    assert result["ok"] is True
    assert result["size_bytes"] == GGUF_HEADER_BYTES + 65536
    assert result["version"] == 3

"""Bounded structural GGUF probe: counts and an optional body floor.

``probe_gguf_header`` validates magic and version; this layer also range-checks
the tensor and metadata-KV counts from the same bounded read, so an obviously
truncated or implausible artifact is demoted before the upstream reader is
constructed. No metadata or tensor payload is read and the probe never raises.
"""

from __future__ import annotations

import pytest

from app.inference.gguf_metadata import (
    GGUF_BODY_FLOOR_CONTRACT,
    GGUF_MAX_METADATA_FIELDS,
    GGUF_MAX_TENSORS,
    GGUF_MIN_METADATA_FIELD_BYTES,
    GGUF_MIN_TENSOR_DESCRIPTOR_BYTES,
    GGUF_STRUCTURE_BYTES,
    compute_gguf_minimum_body_bytes,
    probe_gguf_header,
    probe_gguf_structure,
)


def documented_floor(*, tensors: int, fields: int) -> int:
    """The published lower bound: header + descriptors + metadata KV pairs."""
    return (
        GGUF_STRUCTURE_BYTES
        + tensors * GGUF_MIN_TENSOR_DESCRIPTOR_BYTES
        + fields * GGUF_MIN_METADATA_FIELD_BYTES
    )


def write_gguf(path, *, version: int = 3, tensors: int = 1, fields: int = 2,
               body: bytes = b"\x00" * 64):
    header = (
        b"GGUF"
        + int(version).to_bytes(4, "little")
        + int(tensors).to_bytes(8, "little")
        + int(fields).to_bytes(8, "little")
    )
    path.write_bytes(header + body)
    return path


@pytest.mark.parametrize("version", [2, 3])
def test_structure_accepts_the_versions_this_parser_supports(tmp_path, version):
    artifact = write_gguf(tmp_path / f"model-v{version}.gguf", version=version, tensors=128)

    result = probe_gguf_structure(artifact)

    assert result["contract"] == "niblit.gguf-structure/1"
    assert result["ok"] is True
    assert result["reason"] == f"gguf_v{version}"
    assert result["version"] == version
    assert result["tensor_count"] == 128
    assert result["metadata_field_count"] == 2
    assert result["size_bytes"] > 0


def test_structure_rejects_the_version_the_parser_rejects(tmp_path):
    artifact = write_gguf(tmp_path / "v1.gguf", version=1)

    result = probe_gguf_structure(artifact)

    assert result["ok"] is False
    assert result["reason"] == "gguf_version_unsupported"


@pytest.mark.parametrize("size", [0, 4, 8, GGUF_STRUCTURE_BYTES - 1])
def test_structure_rejects_a_truncated_download(tmp_path, size):
    artifact = tmp_path / "cut.gguf"
    artifact.write_bytes((b"GGUF" + b"\x00" * 20)[:size])

    result = probe_gguf_structure(artifact)

    assert result["ok"] is False
    assert result["reason"] == "artifact_truncated"


def test_structure_rejects_a_renamed_file(tmp_path):
    artifact = tmp_path / "pretend.gguf"
    artifact.write_bytes(b"GGML" + b"\x00" * 20)

    result = probe_gguf_structure(artifact)

    assert result["ok"] is False
    assert result["reason"] == "gguf_magic_invalid"


def test_structure_rejects_a_file_with_no_tensors(tmp_path):
    artifact = write_gguf(tmp_path / "empty.gguf", tensors=0)

    result = probe_gguf_structure(artifact)

    assert result["ok"] is False
    assert result["reason"] == "artifact_no_tensors"


def test_structure_rejects_an_unbounded_tensor_count(tmp_path):
    artifact = write_gguf(tmp_path / "huge.gguf", tensors=GGUF_MAX_TENSORS + 1)

    result = probe_gguf_structure(artifact)

    assert result["ok"] is False
    assert result["reason"] == "artifact_metadata_unbounded"


def test_structure_rejects_an_unbounded_metadata_count(tmp_path):
    artifact = write_gguf(tmp_path / "wide.gguf", fields=GGUF_MAX_METADATA_FIELDS + 1)

    result = probe_gguf_structure(artifact)

    assert result["ok"] is False
    assert result["reason"] == "artifact_metadata_unbounded"


def test_structure_accepts_a_tiny_body_by_default(tmp_path):
    artifact = write_gguf(tmp_path / "tiny.gguf", tensors=4, body=b"\x00" * 4)

    result = probe_gguf_structure(artifact)

    assert result["ok"] is True
    assert GGUF_MIN_METADATA_FIELD_BYTES == 13
    assert result["body_floor_bytes"] == documented_floor(tensors=4, fields=2)
    assert result["body_floor_components"] == {
        "contract": GGUF_BODY_FLOOR_CONTRACT,
        "header_bytes": GGUF_STRUCTURE_BYTES,
        "tensor_descriptor_bytes": 4 * GGUF_MIN_TENSOR_DESCRIPTOR_BYTES,
        "metadata_field_bytes": 2 * GGUF_MIN_METADATA_FIELD_BYTES,
        "per_tensor_descriptor_bytes": GGUF_MIN_TENSOR_DESCRIPTOR_BYTES,
        "per_metadata_field_bytes": GGUF_MIN_METADATA_FIELD_BYTES,
    }


def test_structure_rejects_a_grossly_truncated_body_when_asked(tmp_path):
    artifact = write_gguf(tmp_path / "cut.gguf", tensors=4, body=b"\x00" * 4)

    result = probe_gguf_structure(artifact, reject_truncated_body=True)

    assert result["ok"] is False
    assert result["reason"] == "artifact_structure_truncated"
    assert result["body_floor_bytes"] > result["size_bytes"]


def test_structure_accepts_a_padded_body_when_asked(tmp_path):
    artifact = write_gguf(tmp_path / "padded.gguf", tensors=2, body=b"\x00" * 4096)

    result = probe_gguf_structure(artifact, reject_truncated_body=True)

    assert result["ok"] is True
    assert result["reason"] == "gguf_v3"


def test_structure_refuses_a_file_truncated_inside_the_metadata_table(tmp_path):
    # 200 declared metadata fields but only 16 body bytes: the tensor-only part
    # of the old floor would pass this, the documented floor must not.
    artifact = write_gguf(tmp_path / "kv-cut.gguf", tensors=2, fields=200,
                          body=b"\x00" * 16)

    assert artifact.stat().st_size < documented_floor(tensors=2, fields=200)
    assert probe_gguf_structure(artifact)["ok"] is True
    truncated = probe_gguf_structure(artifact, reject_truncated_body=True)
    assert truncated["ok"] is False
    assert truncated["reason"] == "artifact_structure_truncated"


def test_structure_accepts_a_file_that_meets_the_documented_floor(tmp_path):
    floor = documented_floor(tensors=3, fields=4)
    artifact = write_gguf(tmp_path / "floor.gguf", tensors=3, fields=4,
                          body=b"\x00" * (floor - GGUF_STRUCTURE_BYTES))

    result = probe_gguf_structure(artifact, reject_truncated_body=True)

    assert artifact.stat().st_size >= floor
    assert result["ok"] is True
    assert result["body_floor_bytes"] == floor


def test_structure_reports_a_missing_artifact_without_raising(tmp_path):
    result = probe_gguf_structure(tmp_path / "absent.gguf")

    assert result["ok"] is False
    assert result["reason"] == "artifact_unavailable"


def test_structure_reports_a_directory_without_raising(tmp_path):
    directory = tmp_path / "folder.gguf"
    directory.mkdir()

    result = probe_gguf_structure(directory)

    assert result["ok"] is False
    assert result["reason"] == "artifact_not_a_file"


def test_header_probe_contract_is_unchanged(tmp_path):
    artifact = write_gguf(tmp_path / "model.gguf")

    header = probe_gguf_header(artifact)
    structure = probe_gguf_structure(artifact)

    assert header["contract"] == "niblit.gguf-header/1"
    assert header["ok"] is True
    assert structure["contract"] == "niblit.gguf-structure/1"
    assert structure["ok"] is True


# ── The body floor is one named formula ─────────────────────────────────────


def test_the_helper_matches_the_documented_formula():
    assert compute_gguf_minimum_body_bytes(8, 40) == 24 + 8 * 24 + 40 * 13
    assert compute_gguf_minimum_body_bytes(0, 0) == GGUF_STRUCTURE_BYTES
    assert GGUF_BODY_FLOOR_CONTRACT == "niblit.gguf-body-floor/1"


def test_the_helper_is_monotonic_in_both_counts():
    base = compute_gguf_minimum_body_bytes(10, 10)

    assert compute_gguf_minimum_body_bytes(11, 10) == base + 24
    assert compute_gguf_minimum_body_bytes(10, 11) == base + 13


@pytest.mark.parametrize(
    "values",
    [(-1, 0), (0, -1), (True, 0), (0, True), (1.0, 0), (0, "1"), (None, 0)],
)
def test_the_helper_refuses_counts_it_cannot_trust(values):
    with pytest.raises(ValueError):
        compute_gguf_minimum_body_bytes(*values)


def test_a_body_one_byte_under_the_floor_is_refused(tmp_path):
    floor = documented_floor(tensors=3, fields=4)
    artifact = write_gguf(tmp_path / "under.gguf", tensors=3, fields=4,
                          body=b"\x00" * (floor - GGUF_STRUCTURE_BYTES - 1))

    result = probe_gguf_structure(artifact, reject_truncated_body=True)

    assert artifact.stat().st_size == floor - 1
    assert result["ok"] is False
    assert result["reason"] == "artifact_structure_truncated"


def test_the_probe_reports_the_same_floor_the_helper_computes(tmp_path):
    artifact = write_gguf(tmp_path / "model.gguf", tensors=7, fields=11)

    result = probe_gguf_structure(artifact)

    assert result["body_floor_bytes"] == compute_gguf_minimum_body_bytes(7, 11)
    assert result["body_floor_components"]["contract"] == GGUF_BODY_FLOOR_CONTRACT


def test_a_metadata_unbounded_header_never_computes_a_floor(tmp_path):
    # The count gate runs first: an implausible header is refused instead of
    # producing a floor that would reject the artifact for the wrong reason.
    artifact = write_gguf(tmp_path / "wide.gguf", fields=GGUF_MAX_METADATA_FIELDS + 1)

    result = probe_gguf_structure(artifact, reject_truncated_body=True)

    assert result["reason"] == "artifact_metadata_unbounded"
    assert result["body_floor_bytes"] is None

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter
from gguf.constants import LlamaFileType

from app.inference.gguf_metadata import (
    GGUFMetadataError,
    MAX_GGUF_FILE_BYTES,
    inspect_gguf_metadata,
)


def write_tiny_gguf(path: Path, *, name: str = "tiny-qwen") -> None:
    writer = GGUFWriter(str(path), "qwen2")
    writer.add_name(name)
    writer.add_context_length(4096)
    writer.add_embedding_length(8)
    writer.add_block_count(2)
    writer.add_feed_forward_length(16)
    writer.add_head_count(2)
    writer.add_file_type(LlamaFileType.MOSTLY_Q4_K_M)
    writer.add_quantization_version(2)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(["<unk>", "hello", "world"])
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_chat_template("{{ messages }}")
    writer.add_tensor("token_embd.weight", np.ones((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_inspector_reads_metadata_and_tensor_descriptors_without_weight_digest(tmp_path):
    path = tmp_path / "tiny.gguf"
    write_tiny_gguf(path)

    result = inspect_gguf_metadata(path)

    assert result["schema"] == "niblit.gguf-metadata/1"
    assert result["format"]["version"] >= 2
    assert result["format"]["file_type"] == "MOSTLY_Q4_K_M"
    assert result["model"]["architecture"] == "qwen2"
    assert result["model"]["name"] == "tiny-qwen"
    assert result["model"]["context_length"] == 4096
    assert result["model"]["embedding_length"] == 8
    assert result["model"]["block_count"] == 2
    assert result["tokenizer"]["model"] == "gpt2"
    assert result["tokenizer"]["vocabulary_entries"] == 3
    assert result["tokenizer"]["bos_token_id"] == 1
    assert result["tokenizer"]["eos_token_id"] == 2
    assert result["tokenizer"]["chat_template_bytes"] == len("{{ messages }}")
    assert len(result["tokenizer"]["chat_template_sha256"]) == 64
    assert result["tensors"]["count"] == 1
    assert result["tensors"]["stored_element_count"] == 4
    assert result["tensors"]["type_counts"] == {"F32": 1}
    assert "sha256" not in result["format"]


def test_inspector_caches_by_file_identity_and_invalidates_after_replacement(tmp_path):
    path = tmp_path / "tiny.gguf"
    write_tiny_gguf(path, name="first")
    first = inspect_gguf_metadata(path)
    again = inspect_gguf_metadata(path)
    assert first is again

    write_tiny_gguf(path, name="second")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    second = inspect_gguf_metadata(path)
    assert second["model"]["name"] == "second"
    assert second is not first


def test_inspector_rejects_non_gguf_and_malformed_artifacts(tmp_path):
    text_file = tmp_path / "model.txt"
    text_file.write_text("not gguf", encoding="utf-8")
    with pytest.raises(GGUFMetadataError) as wrong_type:
        inspect_gguf_metadata(text_file)
    assert wrong_type.value.code == "registered_artifact_not_gguf"

    bad_file = tmp_path / "broken.gguf"
    bad_file.write_bytes(b"not a GGUF file")
    with pytest.raises(GGUFMetadataError) as malformed:
        inspect_gguf_metadata(bad_file)
    assert malformed.value.code == "gguf_magic_invalid"


def test_inspector_enforces_file_size_limit_before_mapping(tmp_path, monkeypatch):
    path = tmp_path / "oversized.gguf"
    path.write_bytes(b"GGUF")
    import app.inference.gguf_metadata as module

    monkeypatch.setattr(
        module,
        "_file_identity",
        lambda _path: (MAX_GGUF_FILE_BYTES + 1, 1, 1),
    )
    with pytest.raises(GGUFMetadataError) as caught:
        inspect_gguf_metadata(path)
    assert caught.value.code == "artifact_size_out_of_bounds"


def test_preflight_rejects_hostile_array_count_before_official_reader(tmp_path, monkeypatch):
    import struct
    import app.inference.gguf_metadata as module
    from gguf.constants import GGUFValueType

    path = tmp_path / "hostile.gguf"
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
    key = struct.pack("<Q", 1) + b"x"
    value_type = struct.pack("<I", int(GGUFValueType.ARRAY))
    subtype = struct.pack("<I", int(GGUFValueType.STRING))
    count = struct.pack("<Q", module.MAX_TOKEN_ENTRIES + 1)
    path.write_bytes(header + key + value_type + subtype + count)

    def reader_must_not_run(*_args, **_kwargs):
        raise AssertionError("official reader must not see hostile array lengths")

    monkeypatch.setattr("gguf.GGUFReader", reader_must_not_run)
    with pytest.raises(GGUFMetadataError) as caught:
        inspect_gguf_metadata(path)
    assert caught.value.code == "metadata_array_limit_exceeded"

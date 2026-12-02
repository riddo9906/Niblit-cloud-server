from __future__ import annotations

import hashlib
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any


MAX_GGUF_FILE_BYTES = 128 * 1024**3
MAX_METADATA_FIELDS = 50_000
MAX_TENSORS = 500_000
MAX_METADATA_STRING_BYTES = 256 * 1024
MAX_TOKEN_ENTRIES = 2_000_000


class GGUFMetadataError(ValueError):
    """A bounded GGUF metadata inspection failure with a safe public code."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _file_identity(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return int(info.st_size), int(info.st_mtime_ns), int(getattr(info, "st_ino", 0))


def _field_scalar(fields: dict[str, Any], key: str) -> Any:
    field = fields.get(key)
    if field is None:
        return None
    if not field.types or getattr(field.types[0], "name", "") == "ARRAY":
        return None
    kind = getattr(field.types[0], "name", "")
    if kind == "STRING":
        part = field.parts[-1] if field.parts else None
        size = int(getattr(part, "nbytes", 0))
        if size > MAX_METADATA_STRING_BYTES:
            raise GGUFMetadataError("metadata_string_limit_exceeded")
    try:
        value = field.contents()
    except (UnicodeDecodeError, ValueError, TypeError, OverflowError):
        raise GGUFMetadataError("metadata_field_invalid") from None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_METADATA_STRING_BYTES:
            raise GGUFMetadataError("metadata_string_limit_exceeded")
        return value
    if isinstance(value, (int, float, bool)):
        return value
    return None


def _array_count(fields: dict[str, Any], key: str) -> int | None:
    field = fields.get(key)
    if field is None:
        return None
    if not field.types or getattr(field.types[0], "name", "") != "ARRAY":
        return None
    count = len(field.data)
    if count > MAX_TOKEN_ENTRIES:
        raise GGUFMetadataError("metadata_array_limit_exceeded")
    return int(count)


def _parse_gguf(path: str, expected_identity: tuple[int, int, int]) -> dict[str, Any]:
    try:
        from gguf import GGUFReader
        from gguf.constants import LlamaFileType
    except ImportError:
        raise GGUFMetadataError("gguf_reader_unavailable") from None

    reader = None
    try:
        _preflight_gguf(path, expected_identity[0])
        reader = GGUFReader(path, mode="r")
        fields = reader.fields
        if len(fields) > MAX_METADATA_FIELDS:
            raise GGUFMetadataError("metadata_field_limit_exceeded")
        tensors = reader.tensors
        if len(tensors) > MAX_TENSORS:
            raise GGUFMetadataError("tensor_count_limit_exceeded")

        architecture = _field_scalar(fields, "general.architecture")
        if not isinstance(architecture, str) or not architecture or len(architecture) > 80:
            raise GGUFMetadataError("architecture_metadata_missing")

        def arch_value(name: str) -> Any:
            return _field_scalar(fields, f"{architecture}.{name}")

        file_type_value = _field_scalar(fields, "general.file_type")
        file_type_name = None
        if isinstance(file_type_value, int):
            try:
                file_type_name = LlamaFileType(file_type_value).name
            except ValueError:
                file_type_name = f"unknown:{file_type_value}"

        template = _field_scalar(fields, "tokenizer.chat_template")
        template_bytes = template.encode("utf-8") if isinstance(template, str) else b""
        tokenizer_tokens = _array_count(fields, "tokenizer.ggml.tokens")
        tokenizer_merges = _array_count(fields, "tokenizer.ggml.merges")

        tensor_types = Counter()
        tensor_elements = 0
        for tensor in tensors:
            tensor_types[getattr(tensor.tensor_type, "name", str(tensor.tensor_type))] += 1
            tensor_elements += int(tensor.n_elements)

        file_byte_order = sys.byteorder if getattr(reader, "byte_order", "I") == "I" else (
            "big" if sys.byteorder == "little" else "little"
        )
        format_version = int.from_bytes(reader.data[4:8].tobytes(), byteorder=file_byte_order)
        metadata = {
            "schema": "niblit.gguf-metadata/1",
            "format": {
                "version": format_version,
                "file_type": file_type_name,
                "quantization_version": _field_scalar(fields, "general.quantization_version"),
            },
            "model": {
                "architecture": architecture,
                "name": _field_scalar(fields, "general.name"),
                "author": _field_scalar(fields, "general.author"),
                "license": _field_scalar(fields, "general.license"),
                "source_repo": _field_scalar(fields, "general.source.repo_url"),
                "parameter_count_metadata": _field_scalar(fields, "general.parameter_count"),
                "context_length": arch_value("context_length"),
                "embedding_length": arch_value("embedding_length"),
                "block_count": arch_value("block_count"),
                "feed_forward_length": arch_value("feed_forward_length"),
                "attention_head_count": arch_value("attention.head_count"),
                "attention_head_count_kv": arch_value("attention.head_count_kv"),
                "rope_frequency_base": arch_value("rope.freq_base"),
            },
            "tokenizer": {
                "model": _field_scalar(fields, "tokenizer.ggml.model"),
                "vocabulary_entries": tokenizer_tokens,
                "merge_entries": tokenizer_merges,
                "bos_token_id": _field_scalar(fields, "tokenizer.ggml.bos_token_id"),
                "eos_token_id": _field_scalar(fields, "tokenizer.ggml.eos_token_id"),
                "unknown_token_id": _field_scalar(fields, "tokenizer.ggml.unknown_token_id"),
                "separator_token_id": _field_scalar(fields, "tokenizer.ggml.separator_token_id"),
                "padding_token_id": _field_scalar(fields, "tokenizer.ggml.padding_token_id"),
                "chat_template_bytes": len(template_bytes) if template_bytes else None,
                "chat_template_sha256": hashlib.sha256(template_bytes).hexdigest() if template_bytes else None,
            },
            "tensors": {
                "count": len(tensors),
                "stored_element_count": tensor_elements,
                "type_counts": dict(sorted(tensor_types.items())),
            },
        }
        after = _file_identity(Path(path))
        if after != expected_identity:
            raise GGUFMetadataError("artifact_changed_during_metadata_read")
        return metadata
    except GGUFMetadataError:
        raise
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
        raise GGUFMetadataError("gguf_metadata_parse_failed") from None
    finally:
        if reader is not None:
            mapped = getattr(reader, "data", None)
            mmap = getattr(mapped, "_mmap", None)
            if mmap is not None:
                try:
                    mmap.close()
                except (BufferError, OSError, ValueError):
                    pass


@lru_cache(maxsize=16)
def _cached_parse(path: str, size: int, mtime_ns: int, file_index: int) -> dict[str, Any]:
    return _parse_gguf(path, (size, mtime_ns, file_index))


def inspect_gguf_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse bounded GGUF metadata only; never read tensor payloads or hash weights."""
    try:
        resolved = Path(path).resolve(strict=True)
        if not resolved.is_file() or resolved.suffix.lower() != ".gguf":
            raise GGUFMetadataError("registered_artifact_not_gguf")
        identity = _file_identity(resolved)
    except GGUFMetadataError:
        raise
    except OSError:
        raise GGUFMetadataError("registered_artifact_unavailable") from None
    size, mtime_ns, file_index = identity
    if size <= 0 or size > MAX_GGUF_FILE_BYTES:
        raise GGUFMetadataError("artifact_size_out_of_bounds")
    return _cached_parse(str(resolved), size, mtime_ns, file_index)


GGUF_MAGIC_BYTES = b"GGUF"
GGUF_HEADER_BYTES = 8
GGUF_SUPPORTED_VERSIONS = (2, 3)  # the formats llama.cpp and this parser accept


def probe_gguf_header(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Validate only the GGUF magic and version bytes. Never raises.

    Discovery stays filename-only so it stays fast; this helper is the explicit
    escalation a caller makes when it wants to promote a candidate to verified
    (or demote a corrupt download) without paying for a full metadata parse.
    At most ``GGUF_HEADER_BYTES`` bytes are read.
    """
    result: dict[str, Any] = {
        "contract": "niblit.gguf-header/1",
        "path": str(path),
        "ok": False,
        "reason": "",
        "version": None,
        "size_bytes": 0,
        "magic": None,
    }
    try:
        resolved = Path(path).resolve(strict=True)
        info = resolved.stat()
    except OSError:
        result["reason"] = "artifact_unavailable"
        return result
    result["size_bytes"] = int(info.st_size)
    if not resolved.is_file():
        result["reason"] = "artifact_not_a_file"
        return result
    if int(info.st_size) < GGUF_HEADER_BYTES:
        result["reason"] = "artifact_truncated"
        return result
    try:
        with resolved.open("rb") as handle:
            header = handle.read(GGUF_HEADER_BYTES)
    except OSError:
        result["reason"] = "artifact_unavailable"
        return result
    if len(header) < GGUF_HEADER_BYTES:
        result["reason"] = "artifact_truncated"
        return result
    result["magic"] = header[:4].decode("latin-1")
    if header[:4] != GGUF_MAGIC_BYTES:
        result["reason"] = "gguf_magic_invalid"
        return result
    version = int.from_bytes(header[4:8], "little")
    result["version"] = version
    if version not in GGUF_SUPPORTED_VERSIONS:
        result["reason"] = "gguf_version_unsupported"
        return result
    result["ok"] = True
    result["reason"] = f"gguf_v{version}"
    return result


GGUF_STRUCTURE_BYTES = 24  # magic + version + two uint64 counts
GGUF_MAX_TENSORS = 500_000
GGUF_MAX_METADATA_FIELDS = 50_000
GGUF_MIN_TENSOR_DESCRIPTOR_BYTES = 24
# One metadata KV pair is key-length (8) + value type (4) + at least the smallest
# value payload (a one-byte BOOL). Strings and arrays are larger, so this is a
# true lower bound and the metadata term cannot reject a well-formed file.
GGUF_MIN_METADATA_FIELD_BYTES = 13
GGUF_BODY_FLOOR_CONTRACT = "niblit.gguf-body-floor/1"


def compute_gguf_minimum_body_bytes(tensor_count: int, metadata_field_count: int) -> int:
    """Documented minimum byte length of a structurally valid GGUF v2/v3 file.

    ``24 + tensor_count * 24 + metadata_field_count * 13``: the header, one
    descriptor per tensor, and the smallest possible KV pair per metadata field
    (key length 8 + value type 4 + a one-byte BOOL). Strings and arrays are
    larger, so the metadata term is a true lower bound and cannot reject a
    well-formed file. This is a truncation floor only: it says nothing about
    layout correctness, and :func:`inspect_gguf_metadata` stays authoritative.

    Negative or non-integer counts are refused rather than coerced, because a
    coerced count would silently shrink the floor that the caller relies on.
    """
    for name, value in (
        ("tensor_count", tensor_count),
        ("metadata_field_count", metadata_field_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    return (
        GGUF_STRUCTURE_BYTES
        + tensor_count * GGUF_MIN_TENSOR_DESCRIPTOR_BYTES
        + metadata_field_count * GGUF_MIN_METADATA_FIELD_BYTES
    )


def probe_gguf_structure(
    path: str | os.PathLike[str],
    *,
    reject_truncated_body: bool = False,
) -> dict[str, Any]:
    """Validate GGUF counts, and optionally a plausible body, without parsing.

    The escalation above :func:`probe_gguf_header`: one bounded 24-byte read
    exposes the tensor and metadata-KV counts, so a renamed file, a truncated
    download and an implausible header are refused before the upstream reader
    is ever constructed. Metadata and tensor payloads are never read, and this
    never raises.

    ``reject_truncated_body`` applies a documented lower bound

    ``GGUF_STRUCTURE_BYTES
      + tensor_count * GGUF_MIN_TENSOR_DESCRIPTOR_BYTES
      + metadata_field_count * GGUF_MIN_METADATA_FIELD_BYTES``

    that no structurally valid GGUF v2/v3 file can be shorter than: the metadata
    table precedes the tensor descriptors, and every KV pair and descriptor needs
    at least that many bytes. Including the metadata term means a download cut
    inside the metadata table is refused, which a tensor-only floor misses. It is
    still a truncation floor only — it never claims the layout is correct, and
    :func:`inspect_gguf_metadata` remains the authoritative parser.
    """
    result: dict[str, Any] = {
        "contract": "niblit.gguf-structure/1",
        "path": str(path),
        "ok": False,
        "reason": "",
        "version": None,
        "tensor_count": None,
        "metadata_field_count": None,
        "size_bytes": 0,
        "body_floor_bytes": None,
        "body_floor_components": None,
    }
    try:
        resolved = Path(path).resolve(strict=True)
        info = resolved.stat()
    except OSError:
        result["reason"] = "artifact_unavailable"
        return result
    result["size_bytes"] = int(info.st_size)
    if not resolved.is_file():
        result["reason"] = "artifact_not_a_file"
        return result
    if int(info.st_size) < GGUF_STRUCTURE_BYTES:
        result["reason"] = "artifact_truncated"
        return result
    try:
        with resolved.open("rb") as handle:
            header = handle.read(GGUF_STRUCTURE_BYTES)
    except OSError:
        result["reason"] = "artifact_unavailable"
        return result
    if len(header) < GGUF_STRUCTURE_BYTES:
        result["reason"] = "artifact_truncated"
        return result
    if header[:4] != GGUF_MAGIC_BYTES:
        result["reason"] = "gguf_magic_invalid"
        return result
    version = int.from_bytes(header[4:8], "little")
    result["version"] = version
    if version not in GGUF_SUPPORTED_VERSIONS:
        result["reason"] = "gguf_version_unsupported"
        return result
    tensor_count = int.from_bytes(header[8:16], "little")
    field_count = int.from_bytes(header[16:24], "little")
    result["tensor_count"] = tensor_count
    result["metadata_field_count"] = field_count
    if tensor_count == 0:
        result["reason"] = "artifact_no_tensors"
        return result
    if tensor_count > GGUF_MAX_TENSORS or field_count > GGUF_MAX_METADATA_FIELDS:
        result["reason"] = "artifact_metadata_unbounded"
        return result
    descriptor_bytes = tensor_count * GGUF_MIN_TENSOR_DESCRIPTOR_BYTES
    metadata_bytes = field_count * GGUF_MIN_METADATA_FIELD_BYTES
    floor = compute_gguf_minimum_body_bytes(tensor_count, field_count)
    result["body_floor_bytes"] = floor
    result["body_floor_components"] = {
        "contract": GGUF_BODY_FLOOR_CONTRACT,
        "header_bytes": GGUF_STRUCTURE_BYTES,
        "tensor_descriptor_bytes": descriptor_bytes,
        "metadata_field_bytes": metadata_bytes,
        "per_tensor_descriptor_bytes": GGUF_MIN_TENSOR_DESCRIPTOR_BYTES,
        "per_metadata_field_bytes": GGUF_MIN_METADATA_FIELD_BYTES,
    }
    if reject_truncated_body and int(info.st_size) < floor:
        result["reason"] = "artifact_structure_truncated"
        return result
    result["ok"] = True
    result["reason"] = f"gguf_v{version}"
    return result


MAX_METADATA_BYTES = 64 * 1024 * 1024
MAX_METADATA_KEY_BYTES = 4096
MAX_TENSOR_NAME_BYTES = 4096
MAX_TENSOR_DIMENSIONS = 8


def _preflight_gguf(path: str, file_size: int) -> None:
    """Bound GGUF header/KV/tensor-descriptor parsing before the upstream reader.

    This scanner reads only metadata and tensor descriptors. It never seeks
    into or reads tensor payloads. The official gguf-py reader remains the
    authoritative decoder after the structural/resource preflight succeeds.
    """
    import struct

    try:
        from gguf.constants import GGUF_MAGIC, GGUF_VERSION, GGUFValueType
    except ImportError:
        raise GGUFMetadataError("gguf_reader_unavailable") from None

    scalar_sizes = {
        int(GGUFValueType.UINT8): 1,
        int(GGUFValueType.INT8): 1,
        int(GGUFValueType.UINT16): 2,
        int(GGUFValueType.INT16): 2,
        int(GGUFValueType.UINT32): 4,
        int(GGUFValueType.INT32): 4,
        int(GGUFValueType.FLOAT32): 4,
        int(GGUFValueType.BOOL): 1,
        int(GGUFValueType.UINT64): 8,
        int(GGUFValueType.INT64): 8,
        int(GGUFValueType.FLOAT64): 8,
    }
    string_type = int(GGUFValueType.STRING)
    array_type = int(GGUFValueType.ARRAY)

    def read_exact(handle: Any, count: int) -> bytes:
        if count < 0 or count > file_size:
            raise GGUFMetadataError("gguf_metadata_bounds_invalid")
        data = handle.read(count)
        if len(data) != count:
            raise GGUFMetadataError("gguf_metadata_truncated")
        return data

    with open(path, "rb") as handle:
        if read_exact(handle, 4) != b"GGUF":
            raise GGUFMetadataError("gguf_magic_invalid")
        version_raw = read_exact(handle, 4)
        little_version = int.from_bytes(version_raw, "little")
        byte_order = "big" if little_version & 0xFFFF == 0 else "little"
        version = int.from_bytes(version_raw, byte_order)
        if version not in (2, int(GGUF_VERSION)):
            raise GGUFMetadataError("gguf_version_unsupported")
        endian = "<" if byte_order == "little" else ">"

        counts = read_exact(handle, 16)
        tensor_count, field_count = struct.unpack(endian + "QQ", counts)
        if tensor_count > MAX_TENSORS:
            raise GGUFMetadataError("tensor_count_limit_exceeded")
        if field_count > MAX_METADATA_FIELDS:
            raise GGUFMetadataError("metadata_field_limit_exceeded")

        total_array_entries = 0

        def position_guard() -> None:
            if handle.tell() > file_size:
                raise GGUFMetadataError("gguf_metadata_truncated")
            if handle.tell() - 24 > MAX_METADATA_BYTES:
                raise GGUFMetadataError("metadata_byte_limit_exceeded")

        def skip_string(limit: int) -> int:
            length = struct.unpack(endian + "Q", read_exact(handle, 8))[0]
            if length > limit:
                raise GGUFMetadataError("metadata_string_limit_exceeded")
            if handle.tell() + length > file_size:
                raise GGUFMetadataError("gguf_metadata_truncated")
            handle.seek(length, os.SEEK_CUR)
            position_guard()
            return int(length)

        for _ in range(int(field_count)):
            skip_string(MAX_METADATA_KEY_BYTES)
            value_type = struct.unpack(endian + "I", read_exact(handle, 4))[0]
            if value_type == string_type:
                skip_string(MAX_METADATA_STRING_BYTES)
            elif value_type == array_type:
                subtype = struct.unpack(endian + "I", read_exact(handle, 4))[0]
                count = struct.unpack(endian + "Q", read_exact(handle, 8))[0]
                total_array_entries += int(count)
                if total_array_entries > MAX_TOKEN_ENTRIES:
                    raise GGUFMetadataError("metadata_array_limit_exceeded")
                if subtype == string_type:
                    for _ in range(int(count)):
                        skip_string(MAX_METADATA_STRING_BYTES)
                elif subtype in scalar_sizes:
                    byte_count = int(count) * scalar_sizes[subtype]
                    if byte_count > file_size or handle.tell() + byte_count > file_size:
                        raise GGUFMetadataError("gguf_metadata_truncated")
                    handle.seek(byte_count, os.SEEK_CUR)
                    position_guard()
                else:
                    raise GGUFMetadataError("metadata_array_type_unsupported")
            elif value_type in scalar_sizes:
                read_exact(handle, scalar_sizes[value_type])
            else:
                raise GGUFMetadataError("metadata_value_type_unsupported")
            position_guard()

        for _ in range(int(tensor_count)):
            skip_string(MAX_TENSOR_NAME_BYTES)
            dimensions = struct.unpack(endian + "I", read_exact(handle, 4))[0]
            if dimensions > MAX_TENSOR_DIMENSIONS:
                raise GGUFMetadataError("tensor_dimension_limit_exceeded")
            read_exact(handle, int(dimensions) * 8)
            read_exact(handle, 4)  # tensor storage type
            read_exact(handle, 8)  # relative tensor data offset
            position_guard()

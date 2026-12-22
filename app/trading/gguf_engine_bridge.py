"""Native GGUF metadata/body-floor and capability descriptor helpers for Niblit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.config import default_onnx_model_dir
from app.local_models import gguf_model_dir
from app.trading.mt5_governance import (
    MAX_STEPS_PER_CALL,
    gguf_body_floor_bytes,
    inspect_gguf_header,
)
from app.trading.pattern_cognition import (
    DERIVATIVE_PARAMETER_ROLE_COUNT,
    DERIVATIVE_SCHEMA_VERSION,
)


def _protected_model_subdir() -> Path:
    return Path(default_onnx_model_dir()).resolve()


PROTECTED_MODEL_SUBDIR = _protected_model_subdir()


def list_gguf_candidates(model_dir: str | None = None) -> List[str]:
    """List top-level GGUF files under the configured model dir, excluding e5-small."""
    root = Path(model_dir or gguf_model_dir())
    if not root.exists():
        return []
    protected = _protected_model_subdir()
    results: List[str] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        resolved = entry.resolve()
        if resolved == protected or protected in resolved.parents:
            continue
        if entry.is_file() and entry.suffix.lower() == ".gguf":
            results.append(str(resolved))
    return results


def summarize_gguf_engine_capabilities(model_dir: str | None = None) -> Dict[str, Any]:
    """Return non-mutating summary of native GGUF engine contracts and candidate files."""
    root = Path(model_dir or gguf_model_dir())
    candidates = list_gguf_candidates(str(root))
    inspected = [inspect_gguf_header(path) for path in candidates]
    return {
        "ok": True,
        "model_dir": str(root.resolve()),
        "max_steps_per_call": MAX_STEPS_PER_CALL,
        "derivative_schema_version": DERIVATIVE_SCHEMA_VERSION,
        "derivative_parameter_role_count": DERIVATIVE_PARAMETER_ROLE_COUNT,
        "body_floor_formula": "24 + tensor_count * 24 + metadata_field_count * 13",
        "sample_floor_10_5": gguf_body_floor_bytes(10, 5),
        "gguf_candidates_count": len(candidates),
        "gguf_candidates": inspected,
    }

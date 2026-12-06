"""Fail-closed contract for the operator's explicit GGUF model map.

``GGUF_MODELS_JSON`` (usually set in the gitignored ``.env.local``) bypasses
filename discovery and names model ids directly. A key that drifts from the
canonical ids in ``app.local_models`` registers a model under a spelling no
other subsystem knows: on 2026-12-06 a ``llama-3.2-1b`` key hid llama3 from
GUFF identity while ``SUMMARIZER_MODEL_ID`` and the discovery contract both
said ``llama3.2-1b``. These tests pin both halves of the rule — the key must be
canonical, and its value must name the GGUF that discovery would map to that
same id — so drift fails a test instead of silently changing the runtime
catalogue. A value whose filename no canonical family matches is a problem too:
the map may only assert an identity discovery could also derive.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.config import _load_dotenv
from app.local_models import (
    CANONICAL_MODEL_IDS,
    PRIMARY_MODEL_ID,
    SUMMARIZER_MODEL_ID,
    _match_canonical_id,
    unknown_model_map_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mismatched_model_map_files(model_map: dict[str, str]) -> list[str]:
    """Canonical keys whose value names a different canonical model.

    Reuses discovery's own filename matcher (``_match_canonical_id``), so the
    map is judged by exactly the rule discovery applies. An unrecognised
    filename is not judged here; ``_unidentified_model_map_files`` reports it.
    """
    mismatched: list[str] = []
    for model_id, model_path in model_map.items():
        model_id = str(model_id)
        if model_id not in CANONICAL_MODEL_IDS:
            continue  # non-canonical keys are reported by unknown_model_map_keys
        matched = _match_canonical_id(Path(str(model_path)).name)
        if matched is not None and matched != model_id:
            mismatched.append(f"{model_id} -> {matched} ({model_path})")
    return sorted(mismatched)


def _unidentified_model_map_files(model_map: dict[str, str]) -> list[str]:
    """Canonical keys whose value filename discovery cannot identify.

    Discovery skips such a file (``_match_canonical_id`` returns ``None``), so
    the map would be asserting an identity no other subsystem can derive — and
    nothing prevents that file from holding another model's weights. Reported
    as unverifiable rather than as a known mismatch.
    """
    unidentified: list[str] = []
    for model_id, model_path in model_map.items():
        model_id = str(model_id)
        if model_id not in CANONICAL_MODEL_IDS:
            continue
        if _match_canonical_id(Path(str(model_path)).name) is None:
            unidentified.append(f"{model_id} (unidentified file: {model_path})")
    return sorted(unidentified)


def test_drifted_key_is_reported() -> None:
    """The exact 2026-12-06 drift must be caught, not normalised away."""
    model_map = {
        "llama-3.2-1b": "D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        PRIMARY_MODEL_ID: "D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    }
    assert unknown_model_map_keys(model_map) == ["llama-3.2-1b"]


def test_canonical_ids_are_accepted() -> None:
    model_map = {model_id: f"D:/models/{model_id}.gguf" for model_id in CANONICAL_MODEL_IDS}
    assert unknown_model_map_keys(model_map) == []


def test_canonical_key_pointing_at_wrong_gguf_is_reported() -> None:
    """A canonical key swapping two GGUFs must fail, not pass on the key alone."""
    model_map = {
        PRIMARY_MODEL_ID: "D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        SUMMARIZER_MODEL_ID: "D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    }
    assert unknown_model_map_keys(model_map) == []
    assert _mismatched_model_map_files(model_map) == [
        f"{SUMMARIZER_MODEL_ID} -> {PRIMARY_MODEL_ID} "
        "(D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf)",
        f"{PRIMARY_MODEL_ID} -> {SUMMARIZER_MODEL_ID} "
        "(D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf)",
    ]


def test_canonical_key_on_unidentifiable_gguf_is_reported() -> None:
    """A filename no family matcher recognises must not pass on the key alone."""
    model_map = {PRIMARY_MODEL_ID: "D:/models/model.gguf"}
    assert unknown_model_map_keys(model_map) == []
    assert _mismatched_model_map_files(model_map) == []
    assert _unidentified_model_map_files(model_map) == [
        f"{PRIMARY_MODEL_ID} (unidentified file: D:/models/model.gguf)"
    ]


def test_canonical_key_with_matching_gguf_is_accepted() -> None:
    model_map = {
        PRIMARY_MODEL_ID: "D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        SUMMARIZER_MODEL_ID: "D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    }
    assert _mismatched_model_map_files(model_map) == []


def test_documented_example_model_map_is_canonical() -> None:
    """The tracked template map is the copy CI can see, so it must be clean.

    ``.env.local`` is gitignored, so CI has no operator map to judge; the
    tracked ``.env.example`` is what an operator copies, and it exercises both
    halves of the contract without secrets or a local model directory.
    """
    raw = _load_dotenv(REPO_ROOT / ".env.example").get("GGUF_MODELS_JSON", "")
    assert raw, ".env.example must document GGUF_MODELS_JSON for operators"

    model_map = json.loads(raw)
    assert isinstance(model_map, dict), ".env.example GGUF_MODELS_JSON must be a JSON object"

    unknown = unknown_model_map_keys(model_map)
    assert not unknown, f".env.example uses non-canonical ids: {unknown}"

    mismatched = _mismatched_model_map_files(model_map)
    assert not mismatched, f".env.example points an id at another model's GGUF: {mismatched}"

    unidentified = _unidentified_model_map_files(model_map)
    assert not unidentified, f".env.example names GGUFs discovery cannot identify: {unidentified}"


def test_env_local_model_map_uses_only_canonical_ids() -> None:
    """A present override must not introduce a second spelling for a model."""
    raw = _load_dotenv(REPO_ROOT / ".env.local").get("GGUF_MODELS_JSON", "")
    if not raw:
        pytest.skip(".env.local does not configure GGUF_MODELS_JSON on this machine")

    model_map = json.loads(raw)
    assert isinstance(model_map, dict), "GGUF_MODELS_JSON must be a JSON object"

    unknown = unknown_model_map_keys(model_map)
    assert not unknown, (
        "GGUF_MODELS_JSON keys must be canonical ids from app.local_models "
        f"(for example {SUMMARIZER_MODEL_ID!r}); got {unknown}. "
        "A drifted key silently changes the registered model id."
    )


def test_env_local_model_map_points_at_the_matching_gguf() -> None:
    """Each canonical key must name the GGUF its own id describes."""
    raw = _load_dotenv(REPO_ROOT / ".env.local").get("GGUF_MODELS_JSON", "")
    if not raw:
        pytest.skip(".env.local does not configure GGUF_MODELS_JSON on this machine")

    model_map = json.loads(raw)
    assert isinstance(model_map, dict), "GGUF_MODELS_JSON must be a JSON object"

    mismatched = _mismatched_model_map_files(model_map)
    assert not mismatched, (
        "GGUF_MODELS_JSON values must name the GGUF for their own id "
        f"(filename discovery is the reference); got {mismatched}. "
        "A canonical key on another model's file serves the wrong weights."
    )

    unidentified = _unidentified_model_map_files(model_map)
    assert not unidentified, (
        "GGUF_MODELS_JSON values must be identifiable by the same filename "
        f"matchers discovery uses; got {unidentified}. "
        "An unidentifiable file puts unknown weights under a canonical id."
    )

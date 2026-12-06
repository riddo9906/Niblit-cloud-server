"""Fail-closed contract for the operator's explicit GGUF model map.

``GGUF_MODELS_JSON`` (usually set in the gitignored ``.env.local``) bypasses
filename discovery and names model ids directly. A key that drifts from the
canonical ids in ``app.local_models`` registers a model under a spelling no
other subsystem knows: on 2026-12-06 a ``llama-3.2-1b`` key hid llama3 from
GUFF identity while ``SUMMARIZER_MODEL_ID`` and the discovery contract both
said ``llama3.2-1b``. A canonical key can also be right about the id and wrong
about the file, so both halves are pinned: the key must be canonical, and its
value must name the GGUF discovery would map to that same id. An unidentifiable
filename is a failure too — the map may only assert an identity discovery could
also derive.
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


def _model_map_file_problems(model_map: dict[str, str]) -> list[str]:
    """Canonical keys whose value does not name that id's GGUF.

    Reuses discovery's own filename matcher (``_match_canonical_id``), so the
    map is judged by exactly the rule discovery applies. A mismatch names both
    ids; a filename no matcher recognises is reported as unidentified rather
    than guessed. Non-canonical keys are ``unknown_model_map_keys``' business.
    """
    problems: list[str] = []
    for model_id, model_path in model_map.items():
        model_id = str(model_id)
        if model_id not in CANONICAL_MODEL_IDS:
            continue
        matched = _match_canonical_id(Path(str(model_path)).name)
        if matched is None:
            problems.append(f"{model_id} (unidentified file: {model_path})")
        elif matched != model_id:
            problems.append(f"{model_id} -> {matched} ({model_path})")
    return sorted(problems)


def test_drifted_key_is_reported() -> None:
    """The exact 2026-12-06 drift must be caught, not normalised away."""
    model_map = {
        "llama-3.2-1b": "D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        PRIMARY_MODEL_ID: "D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    }
    assert unknown_model_map_keys(model_map) == ["llama-3.2-1b"]


def test_wrong_gguf_file_is_reported() -> None:
    """A canonical key swapping two GGUFs must fail, not pass on the key alone."""
    model_map = {
        PRIMARY_MODEL_ID: "D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        SUMMARIZER_MODEL_ID: "D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
    }
    assert unknown_model_map_keys(model_map) == []
    assert _model_map_file_problems(model_map) == [
        f"{SUMMARIZER_MODEL_ID} -> {PRIMARY_MODEL_ID} "
        "(D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf)",
        f"{PRIMARY_MODEL_ID} -> {SUMMARIZER_MODEL_ID} "
        "(D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf)",
    ]


def test_unidentifiable_gguf_file_is_reported() -> None:
    """A filename no family matcher recognises must not pass on the key alone."""
    model_map = {PRIMARY_MODEL_ID: "D:/models/model.gguf"}
    assert unknown_model_map_keys(model_map) == []
    assert _model_map_file_problems(model_map) == [
        f"{PRIMARY_MODEL_ID} (unidentified file: D:/models/model.gguf)"
    ]


def test_matching_gguf_files_are_accepted() -> None:
    model_map = {
        PRIMARY_MODEL_ID: "D:/models/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
        SUMMARIZER_MODEL_ID: "D:/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    }
    assert _model_map_file_problems(model_map) == []


def test_documented_example_model_map_is_consistent() -> None:
    """The tracked template map is the copy CI can see, so it must be clean.

    ``.env.local`` is gitignored, so CI has no operator map to judge; the
    tracked ``.env.example`` is what an operator copies, and it exercises both
    halves of the contract without secrets or a local model directory.
    """
    raw = _load_dotenv(REPO_ROOT / ".env.example").get("GGUF_MODELS_JSON", "")
    assert raw, ".env.example must document GGUF_MODELS_JSON for operators"

    model_map = json.loads(raw)
    assert isinstance(model_map, dict), ".env.example GGUF_MODELS_JSON must be a JSON object"
    assert unknown_model_map_keys(model_map) == [], (
        f".env.example uses non-canonical ids: {unknown_model_map_keys(model_map)}"
    )
    assert _model_map_file_problems(model_map) == [], (
        f".env.example misnames its GGUFs: {_model_map_file_problems(model_map)}"
    )


def test_env_local_model_map_is_consistent() -> None:
    """A present override must not respell an id or point it at another model."""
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

    problems = _model_map_file_problems(model_map)
    assert not problems, (
        "GGUF_MODELS_JSON values must be the GGUFs for their own ids, as "
        f"filename discovery identifies them; got {problems}. A canonical key "
        "on another model's file serves the wrong weights."
    )

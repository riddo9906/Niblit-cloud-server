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
also derive. Where the file exists, its own GGUF metadata is read (bounded, no
tensor payloads) and run through the same matcher, so a renamed or rebuilt file
behind a plausible filename fails as well. Finally, an id the map omits is only a
problem when discovery cannot supply it, mirroring the ``setdefault`` merge in
``app/main.py``.

Cost: reading model bytes is the only expensive part, so metadata and digest
verdicts are cached by file identity in ``$NIBLIT_MODEL_IDENTITY_CACHE`` (or the
temp directory). The first run after a model changes pays it once; later runs are
sub-second. ``NIBLIT_MODEL_MAP_SKIP_DIGEST=1`` skips the digest test outright and
reports a skip, never a pass, for a deliberately faster local run.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

from app.agent_team import TASK_ROUTING
from app.config import _load_dotenv
from app.inference.artifact_identity import inspect_gguf_artifact
from app.inference.gguf_metadata import GGUFMetadataError, inspect_gguf_metadata
from app.local_models import (
    CANONICAL_MODEL_IDS,
    PRIMARY_MODEL_ID,
    SUMMARIZER_MODEL_ID,
    _MATCHERS,
    _match_canonical_id,
    discover_local_models,
    gguf_model_dir,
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


def _metadata_canonical_id(metadata: dict[str, object]) -> str | None:
    """Canonical id implied by the GGUF's own ``general.name``.

    Normalising the embedded name to a filename slug lets discovery's matcher
    judge it, so a file's contents are held to the same rule as its path.
    """
    model = metadata.get("model") or {}
    name = model.get("name") if isinstance(model, dict) else None
    slug = re.sub(r"[^a-z0-9.]+", "-", str(name or "").lower()).strip("-")
    return _match_canonical_id(slug) if slug else None


# ``inspect_gguf_metadata`` costs 8-20s per model because the upstream reader
# decodes every metadata field, tokenizer tokens included. That is acceptable
# once per file and not on every pytest run, so the derived answer is cached by
# file identity (path, size, mtime, inode): a changed or replaced GGUF gets a
# new key and is re-read, and the version string invalidates the cache whenever
# the derivation changes.
IDENTITY_CACHE_VERSION = "artifact-identity/1"


def _identity_cache_path() -> Path:
    """Resolved per call: pytest's root conftest redirects the temp directory."""
    configured = (os.getenv("NIBLIT_MODEL_IDENTITY_CACHE") or "").strip()
    root = Path(configured) if configured else Path(tempfile.gettempdir())
    return root / "niblit-model-identity-cache.json"
_IDENTITY_MEMO: dict[tuple[str, int, int, int], dict[str, str | None]] = {}
_DIGEST_MEMO: dict[tuple[str, int, int, int], str] = {}
_IDENTITY_DISK_CACHE: dict[str, dict[str, str | None]] | None = None

PINNED_IDENTITIES_PATH = REPO_ROOT / "config" / "model-artifact-identities.json"
PINNED_IDENTITY_SCHEMA = "niblit.model-artifact-identities/1"


def _identity_signature(path: Path) -> tuple[str, int, int, int]:
    info = path.stat()
    return (
        str(path.resolve()),
        int(info.st_size),
        int(getattr(info, "st_mtime_ns", 0)),
        int(getattr(info, "st_ino", 0)),
    )


def _identity_disk_cache() -> dict[str, dict[str, str | None]]:
    global _IDENTITY_DISK_CACHE
    if _IDENTITY_DISK_CACHE is None:
        try:
            loaded = json.loads(_identity_cache_path().read_text(encoding="utf-8"))
            _IDENTITY_DISK_CACHE = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            _IDENTITY_DISK_CACHE = {}
    return _IDENTITY_DISK_CACHE


def _remember(cache_key: str, entry: dict[str, str | None]) -> None:
    cache = _identity_disk_cache()
    cache[cache_key] = entry
    while len(cache) > 64:
        cache.pop(next(iter(cache)))
    try:
        _identity_cache_path().write_text(json.dumps(cache), encoding="utf-8")
    except OSError:
        pass


def _artifact_digest(path: Path) -> str:
    """SHA-256 of the artifact via the manifest digest machinery, cached."""
    signature = _identity_signature(path)
    cached = _DIGEST_MEMO.get(signature)
    if cached is None:
        cache_key = "|".join(["artifact-digest/1", *(str(part) for part in signature)])
        entry = _identity_disk_cache().get(cache_key) or {}
        cached = entry.get("sha256")
        if not cached:
            cached = str(inspect_gguf_artifact(path, include_sha256=True)["sha256"])
            _remember(cache_key, {"sha256": cached})
        _DIGEST_MEMO[signature] = cached
    return cached


def _pinned_identities() -> dict[str, dict[str, object]]:
    payload = json.loads(PINNED_IDENTITIES_PATH.read_text(encoding="utf-8"))
    assert payload.get("schema") == PINNED_IDENTITY_SCHEMA, (
        f"{PINNED_IDENTITIES_PATH} must carry schema {PINNED_IDENTITY_SCHEMA!r}"
    )
    models = payload.get("models")
    assert isinstance(models, dict), f"{PINNED_IDENTITIES_PATH} must hold a 'models' object"
    return models


def _pinned_artifact_problems(
    model_map: dict[str, str], pins: dict[str, dict[str, object]]
) -> list[str]:
    """Canonical keys whose existing file is not the pinned artifact.

    Size is compared before any digest: a rebuilt or re-quantised file almost
    always differs in length, so the common failure costs one ``stat`` instead
    of reading gigabytes. A byte-identical copy passes, which is correct — the
    claim is about content, not about which directory it sits in.
    """
    problems: list[str] = []
    for model_id, model_path in model_map.items():
        model_id = str(model_id)
        if model_id not in CANONICAL_MODEL_IDS:
            continue
        path = Path(str(model_path))
        if not path.is_file():
            continue
        pin = pins.get(model_id)
        if not pin:
            problems.append(f"{model_id} (no pinned artifact identity): {path}")
            continue
        size = int(path.stat().st_size)
        pinned_size = int(pin["file_size_bytes"])
        if size != pinned_size:
            problems.append(
                f"{model_id} (artifact {size} bytes != pinned {pinned_size}): {path}"
            )
            continue
        digest = _artifact_digest(path)
        if digest != pin["sha256"]:
            problems.append(
                f"{model_id} (artifact sha256 {digest[:12]}... != pinned "
                f"{str(pin['sha256'])[:12]}...): {path}"
            )
    return sorted(problems)


def _artifact_identity(path: Path) -> dict[str, str | None]:
    """Embedded canonical id for *path*, or the parse failure code."""
    signature = _identity_signature(path)
    cache_key = "|".join([IDENTITY_CACHE_VERSION, *(str(part) for part in signature)])
    cached = _IDENTITY_MEMO.get(signature)
    if cached is None:
        cached = _identity_disk_cache().get(cache_key)
    if cached is None:
        try:
            metadata = inspect_gguf_metadata(path)
        except GGUFMetadataError as exc:
            cached = {"id": None, "error": exc.code}
        else:
            cached = {"id": _metadata_canonical_id(metadata), "error": None}
        _remember(cache_key, cached)
    _IDENTITY_MEMO[signature] = cached
    return cached


def _artifact_identity_problems(model_map: dict[str, str]) -> list[str]:
    """Canonical keys whose existing file is itself a different model.

    Reads only GGUF metadata through ``inspect_gguf_metadata`` (bounded, never
    tensor payloads). A path that does not exist is skipped: absence is a
    runtime-availability question, not an identity claim, and CI has no model
    directory at all.
    """
    problems: list[str] = []
    for model_id, model_path in model_map.items():
        model_id = str(model_id)
        if model_id not in CANONICAL_MODEL_IDS:
            continue
        path = Path(str(model_path))
        if not path.is_file():
            continue
        identity = _artifact_identity(path)
        if identity["error"]:
            problems.append(f"{model_id} (artifact unreadable: {identity['error']}): {path}")
            continue
        embedded = identity["id"]
        if embedded != model_id:
            problems.append(
                f"{model_id} (artifact metadata names {embedded or 'no canonical model'}): {path}"
            )
    return sorted(problems)


def _routing_required_model_ids() -> set[str]:
    """Canonical ids the committed task routing can dispatch to.

    Derived from ``TASK_ROUTING`` rather than a second hand-maintained list.
    Only tables present in the repository are consulted: the GUFF specialist
    table exists solely as uncommitted work in one working tree, so importing
    it here would break collection on every other checkout, CI included. Ids it
    routes to are optional lanes until that table is committed, at which point
    this set should grow to match.
    """
    return set(TASK_ROUTING.values())


def _omitted_required_models(model_map: dict[str, str], discovered: dict[str, object]) -> list[str]:
    """Required ids that reach neither the map nor discovery.

    ``ModelManager.configure_local_specs`` merges discovery into the explicit
    map with ``setdefault``, so an id the map omits is still registered when
    the authoritative GGUF directory holds a matching file. Only an id missing
    from both never reaches ``/v1/models`` — that is the llama3 failure mode
    without even a wrong spelling to show for it.
    """
    catalogue = {str(key) for key in model_map} | {str(model_id) for model_id in discovered}
    return sorted(_routing_required_model_ids() - catalogue)


def test_env_local_model_map_matches_pinned_artifacts() -> None:
    """The mapped files must be the exact artifacts pinned for their ids.

    Separated from the rest of the operator check because this is the only
    stage that reads model bytes: it is skipped by an explicit opt-out, so a
    fast local run reports a skip rather than a pass, and CI (no `.env.local`)
    never reaches it at all.
    """
    if (os.getenv("NIBLIT_MODEL_MAP_SKIP_DIGEST") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        pytest.skip("NIBLIT_MODEL_MAP_SKIP_DIGEST set: artifact digests not verified this run")

    raw = _load_dotenv(REPO_ROOT / ".env.local").get("GGUF_MODELS_JSON", "")
    if not raw:
        pytest.skip(".env.local does not configure GGUF_MODELS_JSON on this machine")

    model_map = json.loads(raw)
    assert isinstance(model_map, dict), "GGUF_MODELS_JSON must be a JSON object"

    drifted = _pinned_artifact_problems(model_map, _pinned_identities())
    assert not drifted, (
        "GGUF_MODELS_JSON paths must hold the exact artifact pinned for their id "
        f"(config/model-artifact-identities.json) differs: {drifted}. A rebuild that "
        "keeps its name and size is only caught by its digest; after a deliberate "
        "upgrade run scripts/pin_model_artifacts.py and commit the new pin."
    )


@pytest.mark.parametrize(("canonical_id", "needles"), _MATCHERS)
def test_every_matcher_pair_identifies_its_own_id(
    canonical_id: str, needles: tuple[str, ...]
) -> None:
    """Each discovery matcher must round-trip a filename built from itself.

    CI has no model directory, so this is the only place every id/needles pair
    is exercised there; a pair that cannot identify its own id is a routing hole
    discovery would never fill.
    """
    assert canonical_id in CANONICAL_MODEL_IDS
    assert _match_canonical_id(f"{'-'.join(needles)}-Q4_K_M.gguf") == canonical_id


def test_every_canonical_id_has_a_matcher() -> None:
    """An id with no matcher can never be discovered, only named by hand."""
    assert {canonical_id for canonical_id, _ in _MATCHERS} == CANONICAL_MODEL_IDS


def test_full_canonical_map_is_consistent() -> None:
    """A map naming every canonical id must pass every check unchanged.

    Built from ``_MATCHERS`` so it stays complete as ids are added; this is the
    full-map case CI judges instead of the single-key ``.env.example`` template.
    """
    model_map: dict[str, str] = {}
    for canonical_id, needles in _MATCHERS:
        model_map.setdefault(canonical_id, f"D:/models/{'-'.join(needles)}-Q4_K_M.gguf")

    assert set(model_map) == CANONICAL_MODEL_IDS
    assert unknown_model_map_keys(model_map) == []
    assert _model_map_file_problems(model_map) == []
    assert _artifact_identity_problems(model_map) == []


def _map_without(*omitted: str) -> dict[str, str]:
    return {
        model_id: f"D:/models/{model_id}.gguf"
        for model_id in _routing_required_model_ids()
        if model_id not in omitted
    }


def test_omitted_required_model_is_reported() -> None:
    """An id absent from both sources drops its route out of the catalogue."""
    assert _omitted_required_models(_map_without(SUMMARIZER_MODEL_ID), {}) == [
        SUMMARIZER_MODEL_ID
    ]


def test_omitted_required_model_is_recovered_by_discovery() -> None:
    """The setdefault merge keeps an omitted id that discovery finds."""
    discovered = {SUMMARIZER_MODEL_ID: object()}
    assert _omitted_required_models(_map_without(SUMMARIZER_MODEL_ID), discovered) == []


def test_optional_lane_absence_is_not_a_problem() -> None:
    """qwen2.5-7b and qwen3-1.7b serve no routing lane, so omitting them is fine."""
    assert _omitted_required_models(_map_without(), {}) == []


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


def _isolate_identity_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        sys.modules[__name__], "_identity_cache_path", lambda: tmp_path / "cache.json"
    )
    monkeypatch.setattr(sys.modules[__name__], "_IDENTITY_MEMO", {})
    monkeypatch.setattr(sys.modules[__name__], "_DIGEST_MEMO", {})
    monkeypatch.setattr(sys.modules[__name__], "_IDENTITY_DISK_CACHE", None)


def test_pinned_identities_are_well_formed() -> None:
    pins = _pinned_identities()
    assert pins, "config/model-artifact-identities.json must pin at least one artifact"
    assert set(pins) <= CANONICAL_MODEL_IDS, f"non-canonical pins: {set(pins) - CANONICAL_MODEL_IDS}"
    for model_id, pin in pins.items():
        assert re.fullmatch(r"[0-9a-f]{64}", str(pin.get("sha256", ""))), model_id
        assert int(pin.get("file_size_bytes", 0)) > 0, model_id
        assert str(pin.get("file_name", "")).lower().endswith(".gguf"), model_id


def _pin(size: int, digest: str) -> dict[str, object]:
    return {"file_name": "artifact.gguf", "file_size_bytes": size, "sha256": digest}


def test_matching_pinned_artifact_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = tmp_path / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    artifact.write_bytes(b"x" * 8)
    monkeypatch.setattr(sys.modules[__name__], "_artifact_digest", lambda path: "a" * 64)
    pins = {SUMMARIZER_MODEL_ID: _pin(8, "a" * 64)}
    assert _pinned_artifact_problems({SUMMARIZER_MODEL_ID: str(artifact)}, pins) == []


def test_wrong_artifact_digest_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A rebuild that keeps the name and size is caught only by the digest."""
    artifact = tmp_path / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    artifact.write_bytes(b"x" * 8)
    monkeypatch.setattr(sys.modules[__name__], "_artifact_digest", lambda path: "0" * 64)
    pins = {SUMMARIZER_MODEL_ID: _pin(8, "f" * 64)}
    assert _pinned_artifact_problems({SUMMARIZER_MODEL_ID: str(artifact)}, pins) == [
        f"{SUMMARIZER_MODEL_ID} (artifact sha256 {'0' * 12}... != pinned {'f' * 12}...): {artifact}"
    ]


def test_size_mismatch_is_reported_without_hashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    artifact.write_bytes(b"x" * 8)
    hashed: list[Path] = []
    monkeypatch.setattr(
        sys.modules[__name__], "_artifact_digest", lambda path: hashed.append(path) or "a" * 64
    )
    pins = {SUMMARIZER_MODEL_ID: _pin(9, "a" * 64)}
    assert _pinned_artifact_problems({SUMMARIZER_MODEL_ID: str(artifact)}, pins) == [
        f"{SUMMARIZER_MODEL_ID} (artifact 8 bytes != pinned 9): {artifact}"
    ]
    assert hashed == []


def test_unpinned_artifact_is_reported(tmp_path: Path) -> None:
    artifact = tmp_path / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
    artifact.write_bytes(b"x" * 8)
    assert _pinned_artifact_problems({SUMMARIZER_MODEL_ID: str(artifact)}, {}) == [
        f"{SUMMARIZER_MODEL_ID} (no pinned artifact identity): {artifact}"
    ]


def _counting_probe(monkeypatch: pytest.MonkeyPatch, calls: list[Path]) -> None:
    def fake(path: Path) -> dict[str, object]:
        calls.append(path)
        return {"model": {"name": "Llama 3.2 1B Instruct"}}

    monkeypatch.setattr(sys.modules[__name__], "inspect_gguf_metadata", fake)


def test_identity_probe_runs_once_per_file_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The expensive parse must not repeat while the file is unchanged."""
    calls: list[Path] = []
    _isolate_identity_cache(monkeypatch, tmp_path)
    _counting_probe(monkeypatch, calls)
    gguf = tmp_path / "llama-3.2-1b-instruct-q4_k_m.gguf"
    gguf.write_bytes(b"x" * 8)
    model_map = {SUMMARIZER_MODEL_ID: str(gguf)}

    assert _artifact_identity_problems(model_map) == []
    assert _artifact_identity_problems(model_map) == []
    assert len(calls) == 1

    gguf.write_bytes(b"x" * 16)  # new size means new identity, so re-read
    assert _artifact_identity_problems(model_map) == []
    assert len(calls) == 2


def test_identity_cache_survives_an_empty_memo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh process must reuse the on-disk verdict, not re-parse."""
    calls: list[Path] = []
    _isolate_identity_cache(monkeypatch, tmp_path)
    _counting_probe(monkeypatch, calls)
    gguf = tmp_path / "llama-3.2-1b-instruct-q4_k_m.gguf"
    gguf.write_bytes(b"x" * 8)

    assert _artifact_identity(gguf)["id"] == SUMMARIZER_MODEL_ID
    # Simulate the next pytest process: empty memo, same temp cache file.
    monkeypatch.setattr(sys.modules[__name__], "_IDENTITY_MEMO", {})
    monkeypatch.setattr(sys.modules[__name__], "_IDENTITY_DISK_CACHE", None)
    assert _artifact_identity(gguf)["id"] == SUMMARIZER_MODEL_ID
    assert len(calls) == 1


def test_metadata_of_another_model_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A plausible filename must not launder a file that says it is something else."""
    _isolate_identity_cache(monkeypatch, tmp_path)
    plausible = tmp_path / "qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    plausible.write_bytes(b"GGUF")
    monkeypatch.setattr(
        sys.modules[__name__],
        "inspect_gguf_metadata",
        lambda path: {"model": {"architecture": "llama", "name": "Llama 3.2 1B Instruct"}},
    )

    model_map = {PRIMARY_MODEL_ID: str(plausible)}
    assert _model_map_file_problems(model_map) == []  # the filename alone is plausible
    assert _artifact_identity_problems(model_map) == [
        f"{PRIMARY_MODEL_ID} (artifact metadata names {SUMMARIZER_MODEL_ID}): {plausible}"
    ]


def test_unreadable_artifact_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _isolate_identity_cache(monkeypatch, tmp_path)
    broken = tmp_path / "qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    broken.write_bytes(b"not a gguf")
    monkeypatch.setattr(
        sys.modules[__name__],
        "inspect_gguf_metadata",
        lambda path: (_ for _ in ()).throw(GGUFMetadataError("gguf_magic_invalid")),
    )

    assert _artifact_identity_problems({PRIMARY_MODEL_ID: str(broken)}) == [
        f"{PRIMARY_MODEL_ID} (artifact unreadable: gguf_magic_invalid): {broken}"
    ]


def test_metadata_without_a_canonical_name_is_reported() -> None:
    assert _metadata_canonical_id({"model": {"name": "Some Fine Tune v3"}}) is None
    assert _metadata_canonical_id({"model": {"name": None}}) is None
    assert _metadata_canonical_id({}) is None


def test_artifact_identity_skips_absent_paths() -> None:
    model_map = {PRIMARY_MODEL_ID: "D:/models/definitely-absent-qwen2.5-coder-3b.gguf"}
    assert _artifact_identity_problems(model_map) == []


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
    assert _artifact_identity_problems(model_map) == [], (
        f".env.example points at other models' artifacts: {_artifact_identity_problems(model_map)}"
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

    mislabelled = _artifact_identity_problems(model_map)
    assert not mislabelled, (
        "GGUF_MODELS_JSON paths must hold the model their key names; the files' "
        f"own metadata disagrees: {mislabelled}. A renamed or rebuilt GGUF under "
        "a plausible filename serves the wrong weights."
    )

    if not Path(gguf_model_dir()).is_dir():
        pytest.skip("no authoritative GGUF directory here to merge with")
    omitted = _omitted_required_models(model_map, discover_local_models())
    assert not omitted, (
        "these routing-required ids are in neither GGUF_MODELS_JSON nor local "
        f"discovery, so their routes have no model: {omitted}. Discovery merges "
        "via setdefault, so an omitted id is only fine while its file is found."
    )

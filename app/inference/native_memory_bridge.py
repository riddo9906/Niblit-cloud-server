"""Bridge: Core-authored native memory proposals -> Cloud derivative rows.

Contract: ``niblit.native-memory-bridge/1``.

``docs/MEMORY_OWNERSHIP.md`` makes ``niblit-core`` the only authority for
memory; Cloud stores *derivative* vectors that can be dropped and rebuilt. This
module therefore accepts only a payload that:

* names ``authority == "niblit-core"``;
* is explicitly ``derived`` and names the Core ``doc_id`` it was built from;
* carries a ``mem-<sha256[..24]>`` document id and a 64-hex ``text_sha256``;
* is 384-dimensional, finite and L2-normalised;
* declares the e5 preprocessing version that makes it comparable.

Everything else is refused with a stable code *before* a store is touched.
Nothing here writes memory: the caller supplies a ``PGVectorStore``-compatible
object and this module only validates and upserts one derivative row.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

CONTRACT = "niblit.native-memory-bridge/1"
AUTHORITY = "niblit-core"
EMBEDDING_DIM = 384  # intfloat/multilingual-e5-small
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
PREPROCESSING_VERSION = "niblit.e5-prefix/1"
NORMALISATION_TOLERANCE = 1e-3
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

_DOC_ID = re.compile(r"^mem-[0-9a-f]{24}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class BridgeRefusal(ValueError):
    """A proposal was refused; ``code`` is stable and safe to log or return."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class DerivativeRow:
    """A validated row for the Cloud derivative index."""

    doc_id: str
    vector: Tuple[float, ...]
    metadata: Dict[str, Any]

    @property
    def dimension(self) -> int:
        return len(self.vector)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract": CONTRACT,
            "doc_id": self.doc_id,
            "dimension": self.dimension,
            "metadata": dict(self.metadata),
        }


# ── derivative key policy ────────────────────────────────────────────────────
# One derivative row per Core ``source_doc_id``. Core's doc id is content
# addressed (``mem-<sha256[..24]>``), so a second doc id claiming the same
# ``text_sha256`` is an identity violation, not new information: storing both
# would duplicate a vector invisibly. These actions make every case explicit.
DERIVATIVE_KEY_CONTRACT = "niblit.derivative-key/1"
ACTION_INSERT = "insert"
ACTION_UPSERT_SAME_DOC = "upsert_same_doc"
ACTION_DUPLICATE_CONTENT_CONFLICT = "duplicate_content_conflict"
ACTION_SUPERSEDE = "supersede"


@dataclass(frozen=True)
class DerivativeKeyCheck:
    """Decision for one incoming derivative row against what was already seen.

    ``existing_doc_id`` / ``existing_text_sha256`` are the *previous* row for the
    same ``source_doc_id``, so a caller can report what it replaced instead of
    duplicating it silently.
    """

    doc_id: str
    source_doc_id: str
    text_sha256: str
    existing_doc_id: Optional[str]
    existing_text_sha256: Optional[str]
    action: str

    @property
    def is_duplicate(self) -> bool:
        return self.action == ACTION_DUPLICATE_CONTENT_CONFLICT

    @property
    def supersedes(self) -> Optional[str]:
        return self.existing_doc_id if self.action == ACTION_SUPERSEDE else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract": DERIVATIVE_KEY_CONTRACT,
            "doc_id": self.doc_id,
            "source_doc_id": self.source_doc_id,
            "text_sha256": self.text_sha256,
            "existing_doc_id": self.existing_doc_id,
            "existing_text_sha256": self.existing_text_sha256,
            "action": self.action,
        }


def classify_derivative_key(
    *,
    doc_id: str,
    source_doc_id: str,
    text_sha256: str,
    seen_by_source: Mapping[str, Tuple[str, str]],
) -> DerivativeKeyCheck:
    """Classify an incoming row against ``{source_doc_id: (doc_id, sha256)}``.

    Pure and total: it never mutates ``seen_by_source`` and never raises, so the
    runtime can classify under a lock and act outside it. Rules, in order:

    1. no previous row for the source → :data:`ACTION_INSERT`;
    2. the same ``doc_id`` again → :data:`ACTION_UPSERT_SAME_DOC` (a retry;
       the store replaces the row in place, so it stays idempotent);
    3. a different ``doc_id`` with the same ``text_sha256`` →
       :data:`ACTION_DUPLICATE_CONTENT_CONFLICT` (the caller refuses it);
    4. a different ``doc_id`` with new content → :data:`ACTION_SUPERSEDE`.
    """
    previous = seen_by_source.get(str(source_doc_id))
    if previous is None:
        return DerivativeKeyCheck(
            doc_id=doc_id,
            source_doc_id=source_doc_id,
            text_sha256=text_sha256,
            existing_doc_id=None,
            existing_text_sha256=None,
            action=ACTION_INSERT,
        )
    previous_doc_id, previous_sha = (str(previous[0]), str(previous[1]))
    if previous_doc_id == str(doc_id):
        action = ACTION_UPSERT_SAME_DOC
    elif previous_sha == str(text_sha256):
        action = ACTION_DUPLICATE_CONTENT_CONFLICT
    else:
        action = ACTION_SUPERSEDE
    return DerivativeKeyCheck(
        doc_id=doc_id,
        source_doc_id=source_doc_id,
        text_sha256=text_sha256,
        existing_doc_id=previous_doc_id,
        existing_text_sha256=previous_sha,
        action=action,
    )


def _coerce_vector(raw: Any) -> Tuple[float, ...]:
    if raw is None:
        raise BridgeRefusal("vector_missing")
    if isinstance(raw, (str, bytes, bytearray)) or not hasattr(raw, "__iter__"):
        raise BridgeRefusal("vector_not_a_sequence")
    try:
        values = tuple(float(value) for value in raw)
    except (TypeError, ValueError):
        raise BridgeRefusal("vector_not_numeric") from None
    if len(values) != EMBEDDING_DIM:
        raise BridgeRefusal(
            "vector_dimension_mismatch", f"expected {EMBEDDING_DIM}, got {len(values)}"
        )
    if not all(math.isfinite(value) for value in values):
        raise BridgeRefusal("vector_not_finite")
    norm = math.sqrt(sum(value * value for value in values))
    if abs(norm - 1.0) > NORMALISATION_TOLERANCE:
        raise BridgeRefusal("vector_not_normalised", f"l2_norm={norm:.6f}")
    return values


def _bounded_score(raw: Any) -> float:
    try:
        score = float(0.0 if raw is None else raw)
    except (TypeError, ValueError):
        raise BridgeRefusal("score_not_numeric") from None
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise BridgeRefusal("score_out_of_range")
    return round(score, 9)


def validate_proposal(payload: Mapping[str, Any]) -> DerivativeRow:
    """Validate one ``to_index_payload()`` document; raise on any violation."""
    if not isinstance(payload, Mapping):
        raise BridgeRefusal("proposal_not_mapping")
    if str(payload.get("authority", "")).strip() != AUTHORITY:
        raise BridgeRefusal("authority_not_niblit_core")
    if not bool(payload.get("derived", False)):
        # Core's authoritative proposal is not indexable as a derivative row;
        # Cloud must build its own derivative that names the Core doc_id.
        raise BridgeRefusal("authoritative_proposal_not_accepted")
    doc_id = str(payload.get("doc_id", "")).strip()
    if not _DOC_ID.match(doc_id):
        raise BridgeRefusal("invalid_doc_id")
    source_doc_id = str(payload.get("source_doc_id") or "").strip()
    if not source_doc_id:
        raise BridgeRefusal("missing_source_doc_id")
    if not _DOC_ID.match(source_doc_id):
        raise BridgeRefusal("invalid_source_doc_id")
    text_digest = str(payload.get("text_sha256", "")).strip()
    if not _SHA256.match(text_digest):
        raise BridgeRefusal("invalid_text_sha256")

    embedding = payload.get("embedding")
    if not isinstance(embedding, Mapping):
        raise BridgeRefusal("embedding_block_missing")
    model = str(embedding.get("model", "")).strip()
    if model and model != EMBEDDING_MODEL:
        raise BridgeRefusal("embedding_model_mismatch", model)
    dim = embedding.get("dim")
    if dim is not None:
        try:
            declared_dim = int(dim)
        except (TypeError, ValueError):
            raise BridgeRefusal("embedding_dim_mismatch", str(dim)) from None
        if declared_dim != EMBEDDING_DIM:
            raise BridgeRefusal("embedding_dim_mismatch", str(declared_dim))
    preprocessing = str(embedding.get("preprocessing_version", "")).strip()
    if preprocessing and preprocessing != PREPROCESSING_VERSION:
        raise BridgeRefusal("embedding_preprocessing_mismatch", preprocessing)

    vector = _coerce_vector(payload.get("vector"))
    declared_norm = payload.get("vector_norm")
    if declared_norm is not None:
        try:
            norm = float(declared_norm)
        except (TypeError, ValueError):
            raise BridgeRefusal("vector_norm_invalid") from None
        if not math.isfinite(norm) or abs(norm - 1.0) > NORMALISATION_TOLERANCE:
            raise BridgeRefusal("vector_norm_invalid", f"l2_norm={norm}")

    metadata: Dict[str, Any] = {
        "schema": CONTRACT,
        "authority": AUTHORITY,
        "derived": True,
        "source_doc_id": source_doc_id,
        "text_sha256": text_digest,
        "domain": str(payload.get("domain") or "general"),
        "score": _bounded_score(payload.get("score")),
        "embedding_model": model or EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "preprocessing_version": preprocessing or PREPROCESSING_VERSION,
        "fallback": bool(embedding.get("fallback", False)),
        "query_prefix": str(embedding.get("query_prefix") or QUERY_PREFIX),
        "passage_prefix": str(embedding.get("passage_prefix") or PASSAGE_PREFIX),
        "vector_norm": round(math.sqrt(sum(value * value for value in vector)), 9),
    }
    return DerivativeRow(doc_id=doc_id, vector=vector, metadata=metadata)


def apply_to_store(store: Any, payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate *payload* and upsert it through a pgvector-compatible store.

    The store decides whether the row lands (``upsert`` returns a row id) or is
    refused (it returns ``None``, e.g. a dimension mismatch in a different
    deployment). Either way this returns a receipt instead of raising, so a
    caller can log a refusal without losing the batch.
    """
    row = validate_proposal(payload)
    upsert = getattr(store, "upsert", None)
    if not callable(upsert):
        raise BridgeRefusal("store_not_upsert_capable")
    row_id = upsert(list(row.vector), dict(row.metadata), doc_id=row.doc_id)
    return {
        "contract": CONTRACT,
        "doc_id": row.doc_id,
        "source_doc_id": row.metadata["source_doc_id"],
        "row_id": row_id,
        "inserted": row_id is not None,
        "fallback": row.metadata["fallback"],
        "dimension": row.dimension,
    }


__all__ = [
    "ACTION_DUPLICATE_CONTENT_CONFLICT",
    "ACTION_INSERT",
    "ACTION_SUPERSEDE",
    "ACTION_UPSERT_SAME_DOC",
    "AUTHORITY",
    "BridgeRefusal",
    "CONTRACT",
    "DERIVATIVE_KEY_CONTRACT",
    "DerivativeKeyCheck",
    "DerivativeRow",
    "EMBEDDING_DIM",
    "EMBEDDING_MODEL",
    "NORMALISATION_TOLERANCE",
    "PASSAGE_PREFIX",
    "PREPROCESSING_VERSION",
    "QUERY_PREFIX",
    "apply_to_store",
    "classify_derivative_key",
    "validate_proposal",
]

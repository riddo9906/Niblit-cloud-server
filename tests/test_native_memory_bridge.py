"""Core native proposals -> Cloud derivative rows.

``docs/MEMORY_OWNERSHIP.md`` says Cloud stores derivative vectors and never
authoritative memory, so the bridge's whole job is refusal: an item that is not
a provenance-complete, 384-d, normalised, e5-prefixed derivative must never
reach pgvector. These tests pin both the accepted shape and every refusal code;
no PostgreSQL connection is opened (a fake store records the call instead).
"""

from __future__ import annotations

import math
import random

import pytest

from app.inference.native_memory_bridge import (
    AUTHORITY,
    CONTRACT,
    EMBEDDING_DIM,
    PREPROCESSING_VERSION,
    BridgeRefusal,
    apply_to_store,
    validate_proposal,
)

DOC_ID = "mem-" + "a" * 24


def normalised_vector(seed: int = 7, *, dimension: int = EMBEDDING_DIM):
    rng = random.Random(seed)
    values = [rng.uniform(-1.0, 1.0) for _ in range(dimension)]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


def payload(**overrides):
    base = {
        "contract": "niblit.memory-proposal/1",
        "doc_id": DOC_ID,
        "authority": AUTHORITY,
        "derived": True,
        "source_doc_id": DOC_ID,
        "text_sha256": "b" * 64,
        "domain": "memory",
        "score": 0.25,
        "vector": normalised_vector(),
        "vector_norm": 1.0,
        "embedding": {
            "model": "intfloat/multilingual-e5-small",
            "dim": EMBEDDING_DIM,
            "preprocessing_version": PREPROCESSING_VERSION,
            "query_prefix": "query: ",
            "passage_prefix": "passage: ",
            "fallback": True,
        },
    }
    base.update(overrides)
    return base


def with_embedding(**overrides):
    item = payload()
    template = dict(item["embedding"])
    template.update(overrides)
    item["embedding"] = template
    return item


class FakeStore:
    """Records the upsert call; ``row_id`` controls the reported outcome."""

    def __init__(self, row_id=1) -> None:
        self.row_id = row_id
        self.calls = []

    def upsert(self, vector, metadata, *, doc_id=None):
        self.calls.append({"vector": list(vector), "metadata": dict(metadata), "doc_id": doc_id})
        return self.row_id


# ── Accepted shape ────────────────────────────────────────────────────────────


def test_valid_proposal_becomes_a_derivative_row():
    row = validate_proposal(payload())

    assert row.doc_id == DOC_ID
    assert row.dimension == EMBEDDING_DIM
    assert all(isinstance(value, float) for value in row.vector)


def test_row_metadata_is_provenance_complete():
    metadata = validate_proposal(payload()).metadata

    assert metadata["schema"] == CONTRACT
    assert metadata["authority"] == AUTHORITY
    assert metadata["derived"] is True
    assert metadata["source_doc_id"] == DOC_ID
    assert metadata["text_sha256"] == "b" * 64
    assert metadata["embedding_model"] == "intfloat/multilingual-e5-small"
    assert metadata["embedding_dim"] == EMBEDDING_DIM
    assert metadata["preprocessing_version"] == PREPROCESSING_VERSION
    assert metadata["query_prefix"] == "query: "
    assert metadata["passage_prefix"] == "passage: "
    assert metadata["domain"] == "memory"
    assert metadata["score"] == pytest.approx(0.25)


def test_fallback_is_recorded_truthfully_not_hidden():
    assert validate_proposal(payload()).metadata["fallback"] is True
    assert (
        validate_proposal(with_embedding(fallback=False)).metadata["fallback"] is False
    )


def test_declared_norm_must_match_the_vector():
    assert validate_proposal(payload()).metadata["vector_norm"] == pytest.approx(1.0, abs=1e-9)


# ── Refusals ──────────────────────────────────────────────────────────────────

REFUSALS = [
    (lambda: payload(authority="niblit-cloud"), "authority_not_niblit_core"),
    (lambda: payload(authority=""), "authority_not_niblit_core"),
    (lambda: payload(derived=False), "authoritative_proposal_not_accepted"),
    (lambda: payload(doc_id="doc-1"), "invalid_doc_id"),
    (lambda: payload(doc_id="mem-XYZ"), "invalid_doc_id"),
    (lambda: payload(source_doc_id=""), "missing_source_doc_id"),
    (lambda: payload(source_doc_id="source"), "invalid_source_doc_id"),
    (lambda: payload(text_sha256="not-a-digest"), "invalid_text_sha256"),
    (lambda: payload(embedding=None), "embedding_block_missing"),
    (lambda: with_embedding(model="other/model"), "embedding_model_mismatch"),
    (lambda: with_embedding(dim=768), "embedding_dim_mismatch"),
    (lambda: with_embedding(preprocessing_version="niblit.e5-prefix/0"), "embedding_preprocessing_mismatch"),
    (lambda: payload(vector=None), "vector_missing"),
    (lambda: payload(vector="not-a-vector"), "vector_not_a_sequence"),
    (lambda: payload(vector=["x"] * EMBEDDING_DIM), "vector_not_numeric"),
    (lambda: payload(vector=[0.0] * 3), "vector_dimension_mismatch"),
    (lambda: payload(vector=[float("nan")] * EMBEDDING_DIM), "vector_not_finite"),
    (lambda: payload(vector=[1.0] * EMBEDDING_DIM), "vector_not_normalised"),
    (lambda: payload(score=1.5), "score_out_of_range"),
    (lambda: payload(score=-0.1), "score_out_of_range"),
    (lambda: payload(score="high"), "score_not_numeric"),
    (lambda: payload(vector_norm=0.5), "vector_norm_invalid"),
]


@pytest.mark.parametrize("builder, code", REFUSALS)
def test_invalid_proposals_are_refused_with_a_stable_code(builder, code):
    with pytest.raises(BridgeRefusal) as excinfo:
        validate_proposal(builder())

    assert excinfo.value.code == code


def test_a_non_mapping_payload_is_refused():
    with pytest.raises(BridgeRefusal) as excinfo:
        validate_proposal(["not", "a", "mapping"])

    assert excinfo.value.code == "proposal_not_mapping"


# ── Store adapter ────────────────────────────────────────────────────────────


def test_apply_to_store_upserts_the_validated_row():
    store = FakeStore(row_id=42)

    receipt = apply_to_store(store, payload())

    assert receipt["contract"] == CONTRACT
    assert receipt["doc_id"] == DOC_ID
    assert receipt["source_doc_id"] == DOC_ID
    assert receipt["row_id"] == 42
    assert receipt["inserted"] is True
    assert receipt["dimension"] == EMBEDDING_DIM
    assert len(store.calls) == 1
    call = store.calls[0]
    assert call["doc_id"] == DOC_ID
    assert len(call["vector"]) == EMBEDDING_DIM
    assert call["metadata"]["authority"] == AUTHORITY


def test_apply_to_store_reports_a_refused_upsert():
    store = FakeStore(row_id=None)

    receipt = apply_to_store(store, payload())

    assert receipt["inserted"] is False
    assert receipt["row_id"] is None


def test_apply_to_store_rejects_a_store_without_upsert():
    with pytest.raises(BridgeRefusal) as excinfo:
        apply_to_store(object(), payload())

    assert excinfo.value.code == "store_not_upsert_capable"


def test_apply_to_store_never_touches_the_store_on_refusal():
    store = FakeStore()

    with pytest.raises(BridgeRefusal):
        apply_to_store(store, payload(derived=False))

    assert store.calls == []

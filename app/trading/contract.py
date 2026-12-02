"""Authoritative loader for the cross-repository reasoning-proposal contract.

The wire format is defined once, as JSON Schema 2020-12, in
``app/trading/contracts/market_reasoning_proposal.schema.json``. Niblit Core
ships a byte-identical copy at ``contracts/market_reasoning_proposal.schema.json``
and a cross-repository test asserts the two files agree, so the two sides cannot
drift into "compatible enough" dialects.

Validation here is used on both boundaries: an outbound document is refused if
it does not satisfy the schema, and an inbound document is refused before a
consumer may read it.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

CONTRACT_ID = "niblit.market-reasoning-proposal/1"
SCHEMA_PATH = (
    Path(__file__).resolve().parent / "contracts" / "market_reasoning_proposal.schema.json"
)


@lru_cache(maxsize=1)
def schema() -> dict[str, Any]:
    """Return the parsed contract document."""
    with open(SCHEMA_PATH, encoding="utf-8") as handle:
        document = json.load(handle)
    if document.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        raise RuntimeError("reasoning proposal contract is not JSON Schema 2020-12")
    if document.get("properties", {}).get("contract", {}).get("const") != CONTRACT_ID:
        raise RuntimeError("reasoning proposal contract id drifted from the code constant")
    return document


@lru_cache(maxsize=1)
def schema_sha256() -> str:
    """SHA-256 of the schema file, for provenance records and parity tests."""
    return hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    return Draft202012Validator(schema())


def validate_document(document: Any) -> list[str]:
    """Return human-readable violations; an empty list means conforming."""
    violations = []
    for error in sorted(_validator().iter_errors(document), key=lambda e: list(e.path)):
        location = "$" + "".join(f"[{part!r}]" for part in error.absolute_path)
        violations.append(f"{location}: {error.message}")
    return violations


def is_conforming(document: Any) -> bool:
    return not validate_document(document)


def conforms_or_raise(document: Any) -> dict[str, Any]:
    """Return the document, or raise ``ValueError`` naming every violation."""
    violations = validate_document(document)
    if violations:
        raise ValueError("; ".join(violations))
    return document


def contract_status() -> dict[str, Any]:
    return {
        "contract": CONTRACT_ID,
        "schema_path": str(SCHEMA_PATH),
        "schema_sha256": schema_sha256(),
        "dialect": "https://json-schema.org/draft/2020-12/schema",
    }

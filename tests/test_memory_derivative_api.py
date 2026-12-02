"""Authenticated Core -> Cloud derivative route.

``MemoryRuntime.remember_derivative`` was reachable only from Python. This route
exposes it as ``POST /v1/memory/derivatives`` behind the Core service dependency,
so a refusal keeps a stable status and a stable reason instead of turning into a
generic 500. The runtime is stubbed here: no PostgreSQL connection and no
embedding model are involved, which is what makes the status mapping testable.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.cognitive_gateway import memory_runtime as runtime_module
from app.inference.router import router
from app.security import require_core_service_access

PATH = "/v1/memory/derivatives"
DOC_ID = "mem-" + "a" * 24
SOURCE_DOC_ID = "mem-" + "b" * 24


def unit_vector(index: int = 0) -> list[float]:
    values = [0.0] * 384
    values[index] = 1.0
    return values


def proposal(**overrides) -> dict:
    base = {
        "contract": "niblit.memory-proposal/1",
        "doc_id": DOC_ID,
        "authority": "niblit-core",
        "derived": True,
        "source_doc_id": SOURCE_DOC_ID,
        "text_sha256": "c" * 64,
        "domain": "memory",
        "score": 0.5,
        "vector": unit_vector(),
        "vector_norm": 1.0,
        "embedding": {
            "model": "intfloat/multilingual-e5-small",
            "dim": 384,
            "preprocessing_version": "niblit.e5-prefix/1",
            "fallback": True,
        },
    }
    base.update(overrides)
    return base


class StubRuntime:
    def __init__(self, receipt: dict) -> None:
        self.receipt = receipt
        self.payloads: list[dict] = []

    def remember_derivative(self, payload: dict) -> dict:
        self.payloads.append(payload)
        return self.receipt


@pytest.fixture()
def make_client(monkeypatch):
    def build(receipt: dict):
        stub = StubRuntime(receipt)
        monkeypatch.setattr(runtime_module, "get_memory_runtime", lambda *a, **k: stub)
        app = FastAPI()
        app.include_router(router)
        return TestClient(app), stub

    return build


def test_the_route_requires_core_service_access():
    routes = [route for route in router.routes if getattr(route, "path", "") == PATH]

    assert len(routes) == 1
    dependencies = [dependency.call for dependency in routes[0].dependant.dependencies]
    assert require_core_service_access in dependencies


def test_an_accepted_derivative_returns_201_and_the_receipt(make_client):
    client, stub = make_client(
        {"stored": True, "backend": "pgvector", "memory_id": DOC_ID,
         "action": "insert", "source_doc_id": SOURCE_DOC_ID}
    )

    response = client.post(PATH, json=proposal())

    assert response.status_code == 201
    assert response.json()["memory_id"] == DOC_ID
    assert response.json()["action"] == "insert"
    assert len(stub.payloads) == 1


def test_the_proposal_reaches_the_runtime_unchanged(make_client):
    client, stub = make_client({"stored": True, "backend": "in_memory"})
    body = proposal()

    client.post(PATH, json=body)

    delivered = stub.payloads[0]
    assert delivered["doc_id"] == body["doc_id"]
    assert delivered["source_doc_id"] == body["source_doc_id"]
    assert delivered["text_sha256"] == body["text_sha256"]
    assert delivered["vector"] == body["vector"]


def test_a_duplicate_content_conflict_returns_409(make_client):
    client, _ = make_client(
        {"stored": False, "reason": runtime_module.REASON_DERIVATIVE_KEY_CONFLICT,
         "detail": f"{DOC_ID} already holds text_sha256 cccccccccccc for {SOURCE_DOC_ID}",
         "action": "duplicate_content_conflict"}
    )

    response = client.post(PATH, json=proposal())

    assert response.status_code == 409
    problem = response.json()
    assert problem["type"].endswith("/derivative-key-conflict")
    assert problem["status"] == 409


def test_a_bridge_refusal_returns_422(make_client):
    client, _ = make_client({"stored": False, "reason": "vector_not_normalised"})

    response = client.post(PATH, json=proposal())

    assert response.status_code == 422
    assert response.json()["type"].endswith("/vector-not-normalised")


def test_a_store_failure_returns_503(make_client):
    client, _ = make_client({"stored": False, "reason": "derivative_write_failed"})

    response = client.post(PATH, json=proposal())

    assert response.status_code == 503
    assert response.json()["type"].endswith("/derivative-write-failed")


def test_a_proposal_without_a_vector_never_reaches_the_runtime(make_client):
    client, stub = make_client({"stored": True})
    body = proposal()
    body.pop("vector")

    response = client.post(PATH, json=body)

    assert response.status_code == 422
    assert stub.payloads == []


def test_a_proposal_without_a_source_doc_id_never_reaches_the_runtime(make_client):
    client, stub = make_client({"stored": True})
    body = proposal()
    body.pop("source_doc_id")

    response = client.post(PATH, json=body)

    assert response.status_code == 422
    assert stub.payloads == []

"""Tests for the reasoning-proposal edge: contract, service, transport, ledger.

What each group proves:

* contract parity — the Core and Cloud copies of the schema are the same bytes,
  so a document accepted on one side cannot be rejected as "a different
  dialect" on the other;
* service behaviour — every failure mode abstains, and every produced document
  conforms to the schema and is written to the ledger;
* transport — the endpoint refuses unauthenticated callers with an RFC 9457
  problem document and returns the proposal document itself on success;
* ledger — ``PRAGMA user_version`` records migrations and a v1 database is
  upgraded in place rather than rejected.
"""

from __future__ import annotations

import json
import pathlib
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import reset_config
from app.main import create_app
from app.trading import reasoning_service as service_module
from app.trading.api_models import ReasoningProposalRequest
from app.trading.contract import CONTRACT_ID, SCHEMA_PATH, validate_document
from app.trading.validation_ledger import SCHEMA_VERSION, ValidationLedger, reset_validation_ledger

TOKEN = "integration-token-" + "a" * 32
CORE_SCHEMA = (
    pathlib.Path(__file__).resolve().parents[2]
    / "Niblit"
    / "contracts"
    / "market_reasoning_proposal.schema.json"
)


class FakeModel:
    """Minimal stand-in for the local model manager."""

    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error

    def get_active_model_id(self) -> str:
        return "test-model-q4"

    def chat(self, **_: object) -> SimpleNamespace:
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.text)


@pytest.fixture
def ledger(tmp_path):
    handle = reset_validation_ledger(tmp_path / "ledger.sqlite3")
    service_module.reset_reasoning_service()
    yield handle
    service_module.reset_reasoning_service()


def payload(**overrides):
    base = {
        "contract": CONTRACT_ID,
        "decision_id": "cycle-7",
        "correlation_id": "corr-7",
        "symbol": "EURUSD",
        "side": "buy",
        "confidence": 0.62,
        "rationale": "range breakout with declining volatility",
        "input_evidence_ids": ["obs-1", "trace-1"],
        "market": {
            "symbol": "EURUSD",
            "timeframe": "5m",
            "regime": "trend_up",
            "trend": "up",
            "momentum": "positive",
            "volatility": "low",
            "confidence": 0.7,
            "candles": [
                {
                    "timestamp": 1.0,
                    "open": 1.10,
                    "high": 1.12,
                    "low": 1.09,
                    "close": 1.11,
                    "volume": 5.0,
                }
            ],
        },
    }
    base.update(overrides)
    return base


def request_model(**overrides) -> ReasoningProposalRequest:
    return ReasoningProposalRequest(**payload(**overrides))


class TestContract:
    def test_schema_is_draft_2020_12(self):
        document = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        assert document["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert document["additionalProperties"] is False
        assert "abstained" in document["required"]

    def test_core_and_cloud_schema_copies_are_identical(self):
        if not CORE_SCHEMA.is_file():
            pytest.skip("Niblit Core tree is not present beside this repository")
        assert CORE_SCHEMA.read_bytes() == SCHEMA_PATH.read_bytes()

    def test_abstained_proposal_must_not_carry_a_direction(self):
        document = {
            "contract": CONTRACT_ID,
            "proposal_id": "p1",
            "model_id": "m1",
            "proposed_side": "buy",
            "confidence": 0.4,
            "rationale": "",
            "created_at": 1.0,
            "expires_at": 2.0,
            "producer": "test",
            "input_evidence_ids": [],
            "abstained": True,
        }
        assert validate_document(document)

    def test_non_conforming_document_is_rejected(self):
        assert validate_document({"contract": CONTRACT_ID})


class TestReasoningService:
    def _propose(self, monkeypatch, model, **overrides):
        monkeypatch.setattr(service_module, "get_model_manager", lambda: model)
        return service_module.get_reasoning_service().propose(
            request_model(**overrides), correlation_id="corr-7"
        )

    def test_agreement_produces_a_conforming_document(self, ledger, monkeypatch):
        document, stored = self._propose(
            monkeypatch,
            FakeModel('{"decision": "approve", "confidence": 0.71, "rationale": "aligned"}'),
        )
        assert stored is True
        assert validate_document(document) == []
        assert document["abstained"] is False
        assert document["proposed_side"] == "buy"
        assert document["status"] == "ok"
        assert document["model_id"] == "test-model-q4"
        assert document["decision_id"] == "cycle-7"
        assert document["correlation_id"] == "corr-7"
        assert ledger.lookup_proposal(proposal_id=document["proposal_id"]) is not None

    def test_missing_model_abstains(self, ledger, monkeypatch):
        document, stored = self._propose(monkeypatch, None)
        assert stored is True
        assert document["abstained"] is True
        assert document["proposed_side"] == "abstain"
        assert document["abstain_reason"] == "advisor_model_unavailable"
        assert document["status"] == "unavailable"
        assert validate_document(document) == []

    def test_rejection_abstains(self, ledger, monkeypatch):
        document, _ = self._propose(
            monkeypatch, FakeModel('{"decision": "reject", "confidence": 0.8, "rationale": "no"}')
        )
        assert document["abstained"] is True
        assert document["abstain_reason"] == "advisor_model_rejected"
        assert validate_document(document) == []

    def test_unparseable_response_abstains(self, ledger, monkeypatch):
        document, _ = self._propose(monkeypatch, FakeModel("I think this is fine."))
        assert document["abstain_reason"] == "advisor_response_invalid"
        assert document["confidence"] == 0.0

    def test_inference_error_abstains(self, ledger, monkeypatch):
        document, _ = self._propose(monkeypatch, FakeModel(error=RuntimeError("boom")))
        assert document["abstain_reason"] == "advisor_model_inference_error"
        assert document["abstained"] is True

    def test_unknown_decision_word_abstains(self, ledger, monkeypatch):
        document, _ = self._propose(monkeypatch, FakeModel('{"decision": "maybe"}'))
        assert document["abstain_reason"] == "advisor_response_invalid"

    def test_originating_validation_identity_is_echoed_not_minted(
        self, ledger, monkeypatch
    ):
        """ADR 2026-11-28 decision 5: preserve, never fabricate, provenance."""
        document, stored = self._propose(
            monkeypatch,
            FakeModel('{"decision": "approve", "confidence": 0.6, "rationale": "ok"}'),
            validation_id="val-42",
        )
        assert stored is True
        assert document["validation_id"] == "val-42"
        assert validate_document(document) == []

    def test_absent_validation_is_explicit_and_never_a_random_id(
        self, ledger, monkeypatch
    ):
        """An advisory stage with no validation carries an explicit empty id.

        The previous behaviour minted ``uuid4().hex`` here, which claimed a
        validation record that never existed and was indistinguishable from a
        real one downstream.
        """
        document, _ = self._propose(
            monkeypatch,
            FakeModel('{"decision": "approve", "confidence": 0.6, "rationale": "ok"}'),
        )
        assert document["validation_id"] == ""
        assert validate_document(document) == []
        # The proposal's own ledger identity is separate and still unique.
        assert document["proposal_id"] and document["proposal_id"] != document["validation_id"]


class TestEndpoint:
    @pytest.fixture
    def authed_client(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NIBLIT_TRADING_SERVICE_TOKEN", TOKEN)
        reset_config()
        reset_validation_ledger(tmp_path / "endpoint.sqlite3")
        service_module.reset_reasoning_service()
        monkeypatch.setattr(
            service_module,
            "get_model_manager",
            lambda: FakeModel('{"decision": "approve", "confidence": 0.6, "rationale": "ok"}'),
        )
        client = TestClient(create_app())
        yield client
        service_module.reset_reasoning_service()

    def test_unauthenticated_request_is_an_rfc_9457_problem(self, authed_client):
        response = authed_client.post("/trading/reasoning/proposal", json=payload())
        assert response.status_code == 401
        assert response.headers["content-type"].startswith("application/problem+json")
        body = response.json()
        assert body["code"] == "service_auth_required"
        assert body["type"] == "https://niblit.local/problems/service_auth_required"
        assert body["status"] == 401

    def test_wrong_token_is_rejected(self, authed_client):
        response = authed_client.post(
            "/trading/reasoning/proposal",
            json=payload(),
            headers={"Authorization": "Bearer " + "b" * len(TOKEN)},
        )
        assert response.status_code == 401

    def test_authenticated_request_returns_the_contract_document(self, authed_client):
        response = authed_client.post(
            "/trading/reasoning/proposal",
            json=payload(),
            headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": "corr-header"},
        )
        assert response.status_code == 200
        document = response.json()
        assert validate_document(document) == []
        assert response.headers["x-niblit-contract"] == CONTRACT_ID
        assert response.headers["x-niblit-correlation-id"] == "corr-header"
        assert response.headers["x-niblit-ledger-appended"] == "true"
        assert document["correlation_id"] == "corr-header"

    def test_unsupported_contract_version_is_refused(self, authed_client):
        response = authed_client.post(
            "/trading/reasoning/proposal",
            json=payload(contract="niblit.market-reasoning-proposal/2"),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert response.status_code == 422
        assert response.json()["code"] == "unsupported_contract_version"

    def test_unknown_request_fields_are_rejected(self, authed_client):
        body = payload()
        body["surprise"] = True
        response = authed_client.post(
            "/trading/reasoning/proposal",
            json=body,
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert response.status_code == 422

    def test_history_route_reads_the_ledger(self, authed_client):
        authed_client.post(
            "/trading/reasoning/proposal",
            json=payload(),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        history = authed_client.get(
            "/trading/reasoning/history", headers={"Authorization": f"Bearer {TOKEN}"}
        )
        assert history.status_code == 200
        assert history.json()[0]["decision_id"] == "cycle-7"

    def test_contract_status_route_publishes_digest(self, authed_client):
        response = authed_client.get("/trading/contract/status")
        assert response.status_code == 200
        body = response.json()
        assert body["schema"]["contract"] == CONTRACT_ID
        assert len(body["schema"]["schema_sha256"]) == 64
        assert "gguf_inference" in body["telemetry"]["chain"]


class TestEndpointWithoutConfiguredToken:
    def test_missing_token_refuses_all_requests(self, monkeypatch, tmp_path):
        monkeypatch.delenv("NIBLIT_TRADING_SERVICE_TOKEN", raising=False)
        reset_config()
        reset_validation_ledger(tmp_path / "noauth.sqlite3")
        client = TestClient(create_app())
        response = client.post("/trading/reasoning/proposal", json=payload())
        assert response.status_code == 503
        assert response.json()["code"] == "service_auth_unconfigured"


class TestTelemetry:
    def test_a_request_produces_linked_spans(self, monkeypatch, tmp_path):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        from app.trading import telemetry

        exporter = InMemorySpanExporter()
        telemetry.configure_tracer_provider(exporter)
        monkeypatch.setenv("NIBLIT_TRADING_SERVICE_TOKEN", TOKEN)
        reset_config()
        reset_validation_ledger(tmp_path / "spans.sqlite3")
        service_module.reset_reasoning_service()
        # The route hands the application's own manager to the service, so the
        # advisor has to be installed there. Native Windows Cloud deliberately
        # excludes llama-cpp-python (inference is delegated to the supervised
        # llama.cpp server), and a config-derived manager would try to build an
        # embedded engine this platform does not ship.
        app = create_app()
        app.state.model_manager = FakeModel(
            '{"decision": "approve", "confidence": 0.6, "rationale": "ok"}'
        )
        client = TestClient(app)
        response = client.post(
            "/trading/reasoning/proposal",
            json=payload(),
            headers={"Authorization": f"Bearer {TOKEN}", "X-Request-Id": "corr-span"},
        )
        assert response.status_code == 200
        spans = {span.name: span for span in exporter.get_finished_spans()}
        assert "cloud_request" in spans
        assert "gguf_inference" in spans
        request_span = spans["cloud_request"]
        assert request_span.attributes["niblit.contract"] == CONTRACT_ID
        assert request_span.attributes["niblit.correlation_id"] == "corr-span"
        assert request_span.attributes["niblit.ledger_appended"] is True
        inference = spans["gguf_inference"]
        assert inference.attributes["niblit.model_id"] == "test-model-q4"
        assert "niblit.side" in inference.attributes
        # The prompt itself is never attached to a span.
        assert not any("prompt" in key and key != "niblit.prompt_sha256"
                       for key in inference.attributes)
        service_module.reset_reasoning_service()


class TestTradingAccessTiers:
    """Read/observation vs control-plane authorisation on the real router."""

    @pytest.fixture
    def app_with_token(self, monkeypatch, tmp_path):
        monkeypatch.setenv("NIBLIT_TRADING_SERVICE_TOKEN", TOKEN)
        reset_config()
        reset_validation_ledger(tmp_path / "tiers.sqlite3")
        return create_app()

    def test_read_route_is_open_to_loopback_and_authenticated_callers(self, app_with_token):
        response = TestClient(app_with_token).get("/trading/health")
        assert response.status_code == 200
        authed = TestClient(app_with_token, headers={"Authorization": f"Bearer {TOKEN}"})
        assert authed.get("/trading/portfolio").status_code == 200

    def test_control_route_refuses_loopback_without_a_token(self, app_with_token):
        response = TestClient(app_with_token).post("/trading/pipeline/pause")
        assert response.status_code == 401
        assert response.json()["code"] == "service_auth_required"

    def test_control_route_accepts_the_service_token(self, app_with_token):
        client = TestClient(app_with_token, headers={"Authorization": f"Bearer {TOKEN}"})
        assert client.post("/trading/pipeline/pause").status_code == 200
        assert client.post("/trading/pipeline/resume").status_code == 200

    def test_remote_caller_is_refused_even_without_a_configured_token(self, monkeypatch):
        from types import SimpleNamespace

        from app.problem_details import Problem
        from app.security import require_trading_read_access

        monkeypatch.delenv("NIBLIT_TRADING_SERVICE_TOKEN", raising=False)
        reset_config()
        remote = SimpleNamespace(client=SimpleNamespace(host="203.0.113.9"),
                                 state=SimpleNamespace())
        with pytest.raises(Problem) as excinfo:
            require_trading_read_access(remote, None, None)
        assert excinfo.value.status == 503
        assert excinfo.value.code == "service_auth_unconfigured"

    def test_remote_caller_with_a_wrong_token_is_unauthorised(self, monkeypatch):
        from types import SimpleNamespace

        from app.problem_details import Problem
        from app.security import require_trading_read_access

        monkeypatch.setenv("NIBLIT_TRADING_SERVICE_TOKEN", TOKEN)
        reset_config()
        remote = SimpleNamespace(client=SimpleNamespace(host="203.0.113.9"),
                                 state=SimpleNamespace())
        with pytest.raises(Problem) as excinfo:
            require_trading_read_access(remote, "Bearer " + "z" * len(TOKEN), None)
        assert excinfo.value.status == 401


class TestOtlpExport:
    def test_spans_reach_a_configured_otlp_collector(self, monkeypatch):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        from app.trading import telemetry

        received: list[tuple[str, str, bytes]] = []

        class Collector(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server API
                length = int(self.headers.get("content-length", "0"))
                received.append((self.path, self.headers.get("content-type", ""),
                                 self.rfile.read(length)))
                self.send_response(200)
                self.send_header("content-type", "application/x-protobuf")
                self.send_header("content-length", "0")
                self.end_headers()

            def log_message(self, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Collector)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        host, port = server.server_address
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://{host}:{port}")
        try:
            status = telemetry.configure_from_env(service_name="niblit-cloud-test")
            assert status["configured"] is True
            with telemetry.span("gguf_inference", **{"niblit.model_id": "test-model-q4"}):
                pass
            telemetry.force_flush(5000)
        finally:
            server.shutdown()
            server.server_close()
        assert received, "no OTLP export reached the collector"
        path, content_type, body = received[0]
        assert path == "/v1/traces"
        assert body
        assert "protobuf" in content_type


class TestLedgerMigrations:
    def test_fresh_database_records_the_schema_version(self, tmp_path):
        ledger = ValidationLedger(tmp_path / "fresh.sqlite3")
        assert ledger.schema_version() == SCHEMA_VERSION
        assert ledger.recent_proposals(10) == []

    def test_v1_database_is_upgraded_in_place(self, tmp_path):
        from app.trading.validation_ledger import _MIGRATIONS

        path = tmp_path / "legacy.sqlite3"
        connection = sqlite3.connect(path)
        connection.executescript(
            "BEGIN IMMEDIATE;\n" + _MIGRATIONS[0] + "\nPRAGMA user_version=1;\nCOMMIT;"
        )
        connection.close()

        ledger = ValidationLedger(path)
        assert ledger.schema_version() == SCHEMA_VERSION
        document = {
            "proposal_id": "p-old",
            "decision_id": "d-old",
            "correlation_id": "",
            "status": "ok",
            "abstained": True,
            "contract": CONTRACT_ID,
            "created_at": 1.0,
            "expires_at": 2.0,
        }
        assert ledger.record_proposal(document, symbol="EURUSD", side="buy") is True
        assert ledger.lookup_proposal(proposal_id="p-old")["decision_id"] == "d-old"

    def test_replayed_identical_record_is_idempotent(self, tmp_path):
        ledger = ValidationLedger(tmp_path / "idempotent.sqlite3")
        document = {
            "proposal_id": "p-1",
            "decision_id": "d-1",
            "correlation_id": "",
            "status": "ok",
            "abstained": True,
            "contract": CONTRACT_ID,
            "created_at": 1.0,
            "expires_at": 2.0,
        }
        assert ledger.record_proposal(document) is True
        assert ledger.record_proposal(document) is True

    def test_conflicting_payload_for_an_existing_id_is_refused(self, tmp_path):
        ledger = ValidationLedger(tmp_path / "conflict.sqlite3")
        document = {
            "proposal_id": "p-2",
            "decision_id": "d-2",
            "correlation_id": "",
            "status": "ok",
            "abstained": True,
            "contract": CONTRACT_ID,
            "created_at": 1.0,
            "expires_at": 2.0,
        }
        assert ledger.record_proposal(document) is True
        assert ledger.record_proposal({**document, "status": "unavailable"}) is False
        assert ledger.lookup_proposal(proposal_id="p-2")["status"] == "ok"


class TestApplicationModelManager:
    def test_the_running_apps_manager_is_the_one_that_reasons(self, monkeypatch, tmp_path):
        """The request path must use the application's loaded model manager.

        A second, config-derived manager had an empty model map, so live
        advisory requests abstained as ``advisor_model_unavailable`` while
        inference was healthy and no model was ever asked.
        """
        monkeypatch.setenv("NIBLIT_TRADING_SERVICE_TOKEN", TOKEN)
        reset_config()
        reset_validation_ledger(tmp_path / "app-manager.sqlite3")
        service_module.reset_reasoning_service()

        class AppManager:
            def get_active_model_id(self) -> str:
                return "app-model-q7"

            def chat(self, **kwargs):
                return SimpleNamespace(
                    text='{"decision": "approve", "confidence": 0.5, "rationale": "ok"}'
                )

        app = create_app()
        app.state.model_manager = AppManager()
        response = TestClient(app).post(
            "/trading/reasoning/proposal",
            json=payload(),
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        assert response.status_code == 200
        document = response.json()
        assert document["model_id"] == "app-model-q7"
        assert document["status"] == "ok"

"""OTLP tracing is opt-in: no collector configured means no exporter."""

from __future__ import annotations

import pytest

from app.observability import tracing


@pytest.fixture(autouse=True)
def _clean_tracing(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.setattr(tracing, "_TRACING_INITIALIZED", False)
    yield
    tracing.shutdown_tracing()


def test_no_endpoint_means_exporter_is_disabled_and_never_created():
    assert tracing.otlp_traces_endpoint() == ""
    status = tracing.init_tracing("niblit-cloud-server-test")
    assert status["otlp_endpoint"] == ""
    assert status["exporter"] == "disabled"
    assert status["initialized"] is False
    assert tracing._TRACING_INITIALIZED is False


def test_configured_endpoint_enables_http_exporter(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    assert tracing.otlp_traces_endpoint() == "http://127.0.0.1:4318/v1/traces"
    status = tracing.init_tracing("niblit-cloud-server-test")
    assert status["exporter"] == "otlp_http"
    assert status["initialized"] is True

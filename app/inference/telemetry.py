"""Cloud OpenTelemetry wiring (R21).

Cloud joins the trace Core starts: the W3C `traceparent` on the inbound request
is extracted and used as the parent of a server span, so one research operation
is one trace across four processes. Export is opt-in and safe by default — with
no endpoint and no capture file, spans are no-ops and the service behaves
exactly as before.

Capture writes newline-delimited JSON spans to `NIBLIT_TRACE_JSONL`. That is a
real exporter, not a stand-in for a collector: it is how the cross-pillar trace
is verified locally, and it records no request bodies, prompts or headers.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SERVICE_NAME = "niblit-cloud"
TRACER_NAME = "niblit.cloud.inference"

_lock = threading.Lock()
_provider: Any | None = None
_tracer: Any | None = None
_state = "uninitialised"
_detail = ""


def _endpoint() -> str:
    for name in ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def _traces_endpoint() -> str:
    endpoint = _endpoint()
    if not endpoint:
        return ""
    path = endpoint.rstrip("/")
    return path if path.endswith("/v1/traces") else path + "/v1/traces"


def _capture() -> str:
    return (os.getenv("NIBLIT_TRACE_JSONL") or "").strip()


class JsonlSpanExporter:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Any) -> Any:
        from opentelemetry.sdk.trace.export import SpanExportResult

        try:
            with self._lock:
                with open(self.path, "a", encoding="utf-8") as handle:
                    for span in spans:
                        handle.write(json.dumps(json.loads(span.to_json()), sort_keys=True) + "\n")
        except Exception as exc:
            logger.warning("Cloud span capture failed: %s", exc)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def configure(*, service_version: str = "r21") -> Any | None:
    global _provider, _tracer, _state, _detail
    with _lock:
        if _state != "uninitialised":
            return _provider
        endpoint, capture = _endpoint(), _capture()
        if not endpoint and not capture:
            _state, _detail = "disabled", "no OTLP endpoint or capture file configured"
            return None
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        except ImportError as exc:
            _state, _detail = "unavailable", f"opentelemetry sdk missing: {exc}"
            return None
        provider = TracerProvider(resource=Resource.create({
            "service.name": os.getenv("OTEL_SERVICE_NAME", SERVICE_NAME),
            "service.version": service_version,
            "service.namespace": "niblit",
            "niblit.pillar": "cloud",
        }))
        exporters: list[str] = []
        if endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                provider.add_span_processor(BatchSpanProcessor(
                    OTLPSpanExporter(endpoint=_traces_endpoint())))
                exporters.append(f"otlp:{endpoint}")
            except Exception as exc:
                _detail = f"OTLP exporter unavailable: {type(exc).__name__}"
                logger.warning("Cloud OTLP export disabled: %s", _detail)
        if capture:
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(capture)))
            exporters.append(f"jsonl:{capture}")
        if not exporters:
            _state, _detail = "unavailable", _detail or "no exporter configured"
            return None
        trace.set_tracer_provider(provider)
        _provider, _tracer = provider, trace.get_tracer(TRACER_NAME)
        _state, _detail = "ready", "exporting to " + ", ".join(exporters)
        logger.info("Cloud telemetry ready: %s", _detail)
        return provider


def tracer() -> Any | None:
    if _state == "uninitialised":
        configure()
    return _tracer


def force_flush(timeout_millis: int = 5000) -> bool:
    if _provider is None:
        return False


class _NoOpSpan:
    def set_attribute(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def record_exception(self, *_args: Any, **_kwargs: Any) -> None:
        return None


@contextmanager
def span(name: str, **attributes: Any):
    """Start a child span, or a no-op when tracing is disabled."""
    current = tracer()
    if current is None:
        yield _NoOpSpan()
        return
    with current.start_as_current_span(name) as active:
        for key, value in attributes.items():
            if value is None:
                continue
            try:
                active.set_attribute(key, value)
            except Exception:
                pass
        try:
            yield active
        except Exception as exc:
            try:
                active.record_exception(exc)
                active.set_attribute("niblit.error_class", type(exc).__name__)
            except Exception:
                pass
            raise
    try:
        return bool(_provider.force_flush(timeout_millis))
    except Exception:
        return False


def telemetry_status() -> dict[str, Any]:
    return {"service": SERVICE_NAME, "state": _state, "detail": _detail,
            "endpoint": _endpoint(), "capture": _capture(),
            "provider_configured": _provider is not None,
            "propagation": "w3c-tracecontext"}


class TraceMiddleware:
    """ASGI middleware: extract trace context, emit one server span per request."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or tracer() is None:
            await self.app(scope, receive, send)
            return
        from opentelemetry import context as context_api
        from opentelemetry.propagate import extract

        incoming = {key.decode("latin-1").lower(): value.decode("latin-1")
                    for key, value in (scope.get("headers") or [])}
        token = context_api.attach(extract(incoming))
        status = {"code": 500}
        try:
            with tracer().start_as_current_span("cloud.http.request") as span:
                span.set_attribute("http.request.method", scope.get("method", ""))
                span.set_attribute("url.path", scope.get("path", ""))
                span.set_attribute("niblit.pillar", "cloud")

                async def send_wrapper(message: dict[str, Any]) -> None:
                    if message.get("type") == "http.response.start":
                        status["code"] = int(message.get("status", 0))
                        span.set_attribute("http.response.status_code", status["code"])
                    await send(message)

                await self.app(scope, receive, send_wrapper)
                if status["code"] >= 500:
                    span.set_attribute("niblit.outcome", "error")
        finally:
            context_api.detach(token)


__all__ = ["JsonlSpanExporter", "TraceMiddleware", "configure", "force_flush", "span",
           "telemetry_status", "tracer"]

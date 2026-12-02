"""OpenTelemetry instrumentation for the trading reasoning chain.

Spans follow the required causal chain and carry only non-sensitive scalar
attributes: model identity, contract version, latency and an error
classification. Prompts, rationales and credentials are never attached, because
span attributes are exported to third-party collectors.

When the SDK is absent the module reports that plainly in :func:`telemetry_status`
rather than pretending to emit telemetry.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any, Iterator

logger = logging.getLogger(__name__)

TRACER_NAME = "niblit.cloud.trading"
MAX_ATTRIBUTE_LENGTH = 120

CHAIN = (
    "market_context",
    "lean_analysis",
    "cloud_request",
    "gguf_inference",
    "advisor_assessment",
    "risk_evaluation",
    "trade_intent",
)

try:  # pragma: no cover - exercised by import on every interpreter
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.trace import Status, StatusCode
except ImportError:  # pragma: no cover
    trace = None  # type: ignore[assignment]
    TracerProvider = None  # type: ignore[assignment]
    Status = None  # type: ignore[assignment]
    StatusCode = None  # type: ignore[assignment]

_tracer: Any | None = None
_provider: Any | None = None
_exporter_attached = False


class _NullSpan:
    """Placeholder used only when no OpenTelemetry SDK is installed."""

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None


def configure_tracer_provider(exporter: Any | None = None) -> Any | None:
    """Attach a tracer provider, optionally with an exporter (used by tests)."""
    global _tracer, _provider, _exporter_attached
    if trace is None or TracerProvider is None:
        return None
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    if exporter is not None:
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        provider.add_span_processor(SimpleSpanProcessor(exporter))
        _exporter_attached = True
    _provider = provider
    _tracer = provider.get_tracer(TRACER_NAME)
    return provider


def tracer() -> Any | None:
    global _tracer
    if _tracer is None and trace is not None:
        configure_tracer_provider()
    return _tracer


def _clean(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:MAX_ATTRIBUTE_LENGTH]
    return str(value)[:MAX_ATTRIBUTE_LENGTH]


def _record(span: Any, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        cleaned = _clean(value)
        if cleaned is None:
            continue
        span.set_attribute(key, cleaned)


@contextlib.contextmanager
def span(name: str, **attributes: Any) -> Iterator[Any]:
    """Open a span named after one stage of the causal chain."""
    current = tracer()
    if current is None:
        yield _NullSpan()
        return
    with current.start_as_current_span(name) as open_span:
        _record(open_span, attributes)
        try:
            yield open_span
        except Exception as exc:
            open_span.record_exception(exc)
            open_span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


OTLP_ENDPOINT_ENV = "OTEL_EXPORTER_OTLP_ENDPOINT"
SERVICE_NAME_ENV = "OTEL_SERVICE_NAME"
DEFAULT_SERVICE_NAME = "niblit-cloud"


def configure_from_env(service_name: str | None = None) -> dict[str, Any]:
    """Attach an OTLP/HTTP exporter when an endpoint is configured.

    Follows the OpenTelemetry environment-variable convention rather than a
    Niblit-specific one, so an operator points the process at a collector with
    ``OTEL_EXPORTER_OTLP_ENDPOINT``. Absence of a collector is reported, never
    faked: spans are still created and dropped, and the status says so.
    """
    global _provider, _tracer, _exporter_attached
    if trace is None or TracerProvider is None:
        return {"configured": False, "reason": "sdk_unavailable"}
    endpoint = (os.environ.get(OTLP_ENDPOINT_ENV) or "").strip()
    if not endpoint:
        return {"configured": False, "reason": "otlp_endpoint_unset"}
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:  # pragma: no cover - depends on installation
        logger.warning("OTLP exporter unavailable: %s", exc)
        return {"configured": False, "reason": "exporter_unavailable"}

    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": service_name or os.environ.get(SERVICE_NAME_ENV)
                    or DEFAULT_SERVICE_NAME,
                    "service.version": "0.9.0",
                }
            )
        )
        trace.set_tracer_provider(provider)
    traces_endpoint = (endpoint if endpoint.rstrip("/").endswith("/v1/traces")
                       else endpoint.rstrip("/") + "/v1/traces")
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=traces_endpoint))
    )
    _provider = provider
    _tracer = provider.get_tracer(TRACER_NAME)
    _exporter_attached = True
    logger.info("OTLP trace export configured: %s", traces_endpoint)
    return {"configured": True, "endpoint": traces_endpoint}


def force_flush(timeout_millis: int = 5000) -> bool:
    """Flush buffered spans. Returns False when the provider cannot flush."""
    if _provider is None or not hasattr(_provider, "force_flush"):
        return False
    return bool(_provider.force_flush(timeout_millis))


def telemetry_status() -> dict[str, Any]:
    return {
        "tracer": TRACER_NAME,
        "sdk_available": trace is not None,
        "provider_configured": _provider is not None,
        "exporter_attached": _exporter_attached,
        "otlp_endpoint": (os.environ.get(OTLP_ENDPOINT_ENV) or "") or None,
        "chain": list(CHAIN),
    }

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

_SENSITIVE_KEY_RE = re.compile(r"(prompt|secret|token|password|api_key|authorization|cookie)", re.I)
_TRACING_INITIALIZED = False


def summarize_text_safely(value: str) -> dict[str, Any]:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return {"sha256_16": digest, "chars": len(value)}


def sanitize_span_attributes(attrs: dict[str, Any] | None) -> dict[str, Any]:
    if not attrs:
        return {}
    clean: dict[str, Any] = {}
    for k, v in attrs.items():
        if _SENSITIVE_KEY_RE.search(str(k)):
            if isinstance(v, str):
                meta = summarize_text_safely(v)
                clean[f"{k}.sha256_16"] = meta["sha256_16"]
                clean[f"{k}.chars"] = meta["chars"]
            else:
                clean[f"{k}.redacted"] = True
        elif isinstance(v, (bool, int, float, str)):
            clean[str(k)] = v[:256] if isinstance(v, str) else v
        else:
            clean[str(k)] = str(v)[:256]
    return clean


def otlp_traces_endpoint() -> str:
    """Return the OTLP/HTTP traces URL, or "" when no collector is configured.

    Export is opt-in. Without an explicit endpoint this returns empty so the
    service does not retry a collector that was never deployed (the log spam
    to 127.0.0.1:4318 when nothing listens there).
    """
    base = (
        os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        or ""
    ).strip().rstrip("/")
    if not base:
        return ""
    return base if base.endswith("/v1/traces") else f"{base}/v1/traces"


def init_tracing(service_name: str = "niblit-cloud-server") -> dict[str, Any]:
    global _TRACING_INITIALIZED
    endpoint = otlp_traces_endpoint()
    status: dict[str, Any] = {
        "service_name": service_name,
        "otlp_endpoint": endpoint,
        "sdk_available": False,
        "initialized": _TRACING_INITIALIZED,
    }
    if not endpoint:
        # No collector configured: do not create an exporter that would retry
        # an absent port forever. This is the safe default.
        status["exporter"] = "disabled"
        return status
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        return status

    status["sdk_available"] = True
    if _TRACING_INITIALIZED:
        status["initialized"] = True
        return status

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter(endpoint=endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        status["exporter"] = "otlp_http"
    except Exception:
        status["exporter"] = "noop_provider"

    trace.set_tracer_provider(provider)
    _TRACING_INITIALIZED = True
    status["initialized"] = True
    return status


def shutdown_tracing() -> None:
    global _TRACING_INITIALIZED
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        if hasattr(provider, "shutdown"):
            provider.shutdown()
    except Exception:
        pass
    finally:
        _TRACING_INITIALIZED = False

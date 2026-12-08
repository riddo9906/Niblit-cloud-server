"""Authenticated Cloud client for Core's executor approval and lease authority."""
from __future__ import annotations

import os
import socket
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

CORE_URL_ENV = "NIBLIT_CORE_EXECUTOR_URL"
CORE_TOKEN_ENV = "NIBLIT_CORE_DESK_TOKEN"
DEFAULT_CORE_URL = "http://127.0.0.1:8801"


class CoreExecutorRefused(RuntimeError):
    def __init__(self, code: str, status_code: int = 503, retry_after: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code
        self.retry_after = retry_after


class CoreExecutorClient:
    """Fail-closed transport; Cloud cannot create approvals or bypass Core."""

    def __init__(self, *, timeout: float = 5.0) -> None:
        self.base_url = (os.getenv(CORE_URL_ENV) or DEFAULT_CORE_URL).strip().rstrip("/")
        self.token = (os.getenv(CORE_TOKEN_ENV) or "").strip()
        parts = urlsplit(self.base_url)
        if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parts.port not in (None, 8801) or parts.path or parts.query or parts.fragment):
            raise CoreExecutorRefused("core_executor_url_must_be_loopback_8801")
        if len(self.token) < 32:
            raise CoreExecutorRefused("core_executor_service_token_unconfigured")
        self.timeout = timeout

    def _post(self, path: str, body: Mapping[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False, follow_redirects=False) as client:
                response = client.post(self.base_url + path, json=dict(body), headers=headers)
        except httpx.HTTPError as exc:
            raise CoreExecutorRefused("core_executor_unavailable") from exc
        if response.status_code >= 400:
            code = "core_executor_refused"
            try:
                detail = response.json().get("detail")
                if isinstance(detail, dict):
                    code = str(detail.get("code") or code)
                elif isinstance(detail, str):
                    code = detail
            except (ValueError, AttributeError):
                pass
            raise CoreExecutorRefused(code, response.status_code,
                                      response.headers.get("Retry-After", ""))
        try:
            result = response.json()
        except ValueError as exc:
            raise CoreExecutorRefused("core_executor_invalid_response", 502) from exc
        if not isinstance(result, dict):
            raise CoreExecutorRefused("core_executor_invalid_response", 502)
        return result

    def consume(self, *, approval_id: str, ticket: Mapping[str, Any],
                trace_id: str) -> dict[str, Any]:
        return self._post(
            f"/v1/executor/approvals/{approval_id}/consume",
            {"ticket": dict(ticket), "trace_id": trace_id},
        )

    def acquire(self, *, trace_id: str, owner_identity: str,
                ttl_seconds: int = 60) -> dict[str, Any]:
        return self._post(
            "/v1/executor/leases/acquire",
            {"mutation": "demo.order.submit", "owner_identity": owner_identity,
             "host": socket.gethostname(), "pid": os.getpid(),
             "trace_id": trace_id, "ttl_seconds": ttl_seconds},
        )

    def heartbeat(self, *, lease_id: str, owner_identity: str,
                  trace_id: str, ttl_seconds: int = 60) -> dict[str, Any]:
        return self._post(
            f"/v1/executor/leases/{lease_id}/heartbeat",
            {"owner_identity": owner_identity, "trace_id": trace_id,
             "ttl_seconds": ttl_seconds},
        )

    def release(self, *, lease_id: str, owner_identity: str,
                trace_id: str) -> dict[str, Any]:
        return self._post(
            f"/v1/executor/leases/{lease_id}/release",
            {"owner_identity": owner_identity, "trace_id": trace_id},
        )

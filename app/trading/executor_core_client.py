"""Authenticated Cloud client for Core's executor approval and lease authority."""
from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

from app.trading.mt5_governance import NIBLIT_CORE_PORT

CORE_URL_ENV = "NIBLIT_CORE_EXECUTOR_URL"
CORE_TOKEN_ENV = "NIBLIT_CLOUD_EXECUTOR_TOKEN"
DEFAULT_CORE_URL = f"http://127.0.0.1:{NIBLIT_CORE_PORT}"
_GRANT_SEAL = object()


@dataclass(frozen=True)
class CoreExecutionGrant:
    approval_id: str
    lease_id: str
    trace_id: str
    _seal: object


def is_core_execution_grant(value: Any) -> bool:
    return (
        isinstance(value, CoreExecutionGrant)
        and value._seal is _GRANT_SEAL
        and bool(value.approval_id and value.lease_id and value.trace_id)
    )


class CoreExecutorRefused(RuntimeError):
    def __init__(self, code: str, status_code: int = 503, retry_after: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.status_code = status_code
        self.retry_after = retry_after


class CoreExecutorClient:
    """Fail-closed transport; Cloud cannot create approvals or bypass Core."""

    def __init__(self, *, timeout: float = 5.0, token: str | None = None) -> None:
        self.base_url = (os.getenv(CORE_URL_ENV) or DEFAULT_CORE_URL).strip().rstrip("/")
        self.token = (token if token is not None else os.getenv(CORE_TOKEN_ENV) or "").strip()
        if len(self.token) < 32:
            raise CoreExecutorRefused("core_executor_service_token_unconfigured")
        parts = urlsplit(self.base_url)
        if (parts.scheme != "http" or parts.hostname not in {"127.0.0.1", "localhost", "::1"}
                or parts.port not in (None, NIBLIT_CORE_PORT) or parts.path or parts.query or parts.fragment):
            raise CoreExecutorRefused("core_executor_url_must_be_core_loopback")
        self.timeout = timeout
        self._consumed_receipts: dict[str, str] = {}
        self._lease_receipts: dict[str, str] = {}

    def _post(self, path: str, body: Mapping[str, Any]) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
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
        result = self._post(
            f"/v1/executor/approvals/{approval_id}/consume",
            {"ticket": dict(ticket), "trace_id": trace_id},
        )
        if result.get("consumed") is True and result.get("trace_id") == trace_id:
            self._consumed_receipts[str(result.get("approval_id") or "")] = trace_id
        return result

    def acquire(self, *, trace_id: str, owner_identity: str,
                ttl_seconds: int = 60,
                mutation: str = "demo.order.submit") -> dict[str, Any]:
        result = self._post(
            "/v1/executor/leases/acquire",
            {"mutation": mutation, "owner_identity": owner_identity,
             "host": socket.gethostname(), "pid": os.getpid(),
             "trace_id": trace_id, "ttl_seconds": ttl_seconds},
        )
        if result.get("lease_id") and result.get("trace_id") == trace_id:
            self._lease_receipts[str(result["lease_id"])] = trace_id
        return result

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

    def execution_grant(self, consumed: Mapping[str, Any], lease: Mapping[str, Any],
                        trace_id: str) -> CoreExecutionGrant:
        approval_id = str(consumed.get("approval_id") or "")
        lease_id = str(lease.get("lease_id") or "")
        if (consumed.get("consumed") is not True or consumed.get("trace_id") != trace_id
                or lease.get("trace_id") != trace_id
                or self._consumed_receipts.get(approval_id) != trace_id
                or self._lease_receipts.get(lease_id) != trace_id):
            raise CoreExecutorRefused("core_execution_grant_invalid", 502)
        # Consume the local receipt cache so a grant cannot be minted twice.
        self._consumed_receipts.pop(approval_id, None)
        self._lease_receipts.pop(lease_id, None)
        return CoreExecutionGrant(approval_id, lease_id, trace_id, _GRANT_SEAL)

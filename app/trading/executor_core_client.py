"""Authenticated Cloud client for Core's executor approval and lease authority."""
from __future__ import annotations

import math
import os
import re
import socket
import time
from dataclasses import dataclass
from typing import Any, Mapping
from urllib.parse import urlsplit

import httpx

from app.trading.mt5_governance import NIBLIT_CORE_PORT

CORE_URL_ENV = "NIBLIT_CORE_EXECUTOR_URL"
CORE_TOKEN_ENV = "NIBLIT_CLOUD_EXECUTOR_TOKEN"
DEFAULT_CORE_URL = f"http://127.0.0.1:{NIBLIT_CORE_PORT}"
_GRANT_SEAL = object()
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class CoreExecutionGrant:
    approval_id: str
    lease_id: str
    trace_id: str
    mutation: str
    owner_identity: str
    binding_digest: str
    expires_at: float
    _seal: object


def core_execution_grant_error(value: Any, *, trace_id: str, mutation: str,
                               now: float | None = None) -> str:
    """Return a stable refusal code, or an empty string for a valid grant."""
    if not isinstance(value, CoreExecutionGrant) or value._seal is not _GRANT_SEAL:
        return "core_execution_grant_required"
    if not value.approval_id or not value.lease_id or not value.owner_identity:
        return "core_execution_grant_required"
    if str(value.trace_id or "") != str(trace_id or ""):
        return "lease_trace_mismatch"
    if str(value.mutation or "") != str(mutation or ""):
        return "lease_mutation_mismatch"
    expires_at = float(value.expires_at or 0.0)
    if not math.isfinite(expires_at) or expires_at <= (time.time() if now is None else now):
        return "lease_expired"
    if not _DIGEST_RE.fullmatch(str(value.binding_digest or "")):
        return "lease_binding_mismatch"
    return ""


def is_core_execution_grant(value: Any) -> bool:
    if not isinstance(value, CoreExecutionGrant) or value._seal is not _GRANT_SEAL:
        return False
    if not (value.approval_id and value.lease_id and value.trace_id and value.mutation
            and value.owner_identity and _DIGEST_RE.fullmatch(str(value.binding_digest or ""))):
        return False
    expires_at = float(value.expires_at or 0.0)
    return math.isfinite(expires_at) and expires_at > time.time()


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

    @staticmethod
    def _digest(value: Any) -> str:
        digest = str(value or "").strip().lower()
        return digest if _DIGEST_RE.fullmatch(digest) else ""

    @staticmethod
    def _expiry(value: Any) -> float:
        try:
            expiry = float(value)
        except (TypeError, ValueError):
            return 0.0
        return expiry if math.isfinite(expiry) else 0.0

    def consume(self, *, approval_id: str, ticket: Mapping[str, Any],
                trace_id: str, lease_id: str, owner_identity: str,
                mutation: str = "demo.order.submit") -> dict[str, Any]:
        if not lease_id or not owner_identity or not mutation:
            raise CoreExecutorRefused("lease_required", 422)
        result = self._post(
            f"/v1/executor/approvals/{approval_id}/consume",
            {"ticket": dict(ticket), "trace_id": trace_id, "lease_id": lease_id,
             "owner_identity": owner_identity, "mutation": mutation},
        )
        if (result.get("consumed") is not True
                or str(result.get("approval_id") or "") != str(approval_id)
                or result.get("trace_id") != trace_id
                or str(result.get("lease_id") or "") != str(lease_id)
                or result.get("lease_consumed") is not True
                or str(result.get("mutation") or "") != str(mutation)
                or not self._digest(result.get("binding_digest"))):
            raise CoreExecutorRefused("core_execution_grant_invalid", 502)
        self._consumed_receipts[str(approval_id)] = trace_id
        return result

    def acquire(self, *, trace_id: str, owner_identity: str, approval_id: str,
                ttl_seconds: int = 60,
                mutation: str = "demo.order.submit") -> dict[str, Any]:
        if not approval_id:
            raise CoreExecutorRefused("approval_required", 422)
        result = self._post(
            "/v1/executor/leases/acquire",
            {"mutation": mutation, "owner_identity": owner_identity,
             "host": socket.gethostname(), "pid": os.getpid(),
             "trace_id": trace_id, "approval_id": approval_id,
             "ttl_seconds": ttl_seconds},
        )
        if (not result.get("lease_id")
                or str(result.get("approval_id") or "") != str(approval_id)
                or result.get("trace_id") != trace_id
                or str(result.get("mutation") or "") != str(mutation)
                or str(result.get("owner_identity") or "") != str(owner_identity)
                or not self._digest(result.get("binding_digest"))
                or self._expiry(result.get("expires_at")) <= time.time()):
            raise CoreExecutorRefused("core_lease_invalid", 502)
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
                        trace_id: str, *, mutation: str | None = None) -> CoreExecutionGrant:
        approval_id = str(consumed.get("approval_id") or "")
        lease_id = str(lease.get("lease_id") or "")
        lease_mutation = str(lease.get("mutation") or "")
        consumed_mutation = str(consumed.get("mutation") or "")
        binding_digest = self._digest(lease.get("binding_digest"))
        expires_at = self._expiry(lease.get("expires_at"))
        owner_identity = str(lease.get("owner_identity") or "")
        valid = (
            consumed.get("consumed") is True
            and consumed.get("trace_id") == trace_id
            and consumed.get("lease_id") == lease_id
            and consumed.get("lease_consumed") is True
            and consumed.get("mutation") == lease_mutation
            and consumed_mutation == lease_mutation
            and lease.get("approval_id") == approval_id
            and lease.get("trace_id") == trace_id
            and binding_digest
            and self._digest(consumed.get("binding_digest")) == binding_digest
            and expires_at > time.time()
            and owner_identity
            and self._consumed_receipts.get(approval_id) == trace_id
            and self._lease_receipts.get(lease_id) == trace_id
        )
        if mutation is not None and lease_mutation != mutation:
            valid = False
        if not valid:
            raise CoreExecutorRefused("core_execution_grant_invalid", 502)
        # Consume the local receipt cache so a grant cannot be minted twice.
        self._consumed_receipts.pop(approval_id, None)
        self._lease_receipts.pop(lease_id, None)
        return CoreExecutionGrant(
            approval_id=approval_id, lease_id=lease_id, trace_id=trace_id,
            mutation=lease_mutation, owner_identity=owner_identity,
            binding_digest=binding_digest, expires_at=expires_at,
            _seal=_GRANT_SEAL,
        )

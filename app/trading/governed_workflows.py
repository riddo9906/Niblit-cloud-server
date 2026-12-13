from __future__ import annotations

from copy import deepcopy
from functools import wraps
from pathlib import Path
import os
import threading
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
import uuid

from app.trading.governed_ledger import (
    GENESIS_HASH,
    DurableGovernedLedger,
    calculate_entry_hash,
)

from app.trading.mt5_governance import (  # single governance source
    DEFAULT_EDGE_PORTS,
    DEFAULT_TRADING_BACKEND,
    EXPECTED_RESTART_PLAN,
    EXPECTED_RESTART_SERVICES,
    NIBLIT_BRAIN_PORT,
    NIBLIT_CORE_PORT,
    NIBLIT_MCP_GATEWAY_PORT,
    PROTECTED_POSITION_ID,
    REQUIRED_LOCAL_HEALTH_PORTS,
    RESTART_HEALTH_CHECKS,
    UI_EXE_ENV,
)


def build_restart_plan_manifest(
    *,
    observed_services: Dict[str, Dict[str, int]],
    change_id: str,
    rollback_criteria: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build a non-executable, PID-pinned restart plan from a read-only snapshot.

    This is a planning contract only. It performs no process inspection or restart;
    callers must provide a fresh observed snapshot and obtain a separate approval.
    """
    observed = observed_services if isinstance(observed_services, dict) else {}
    service_set_matches = set(observed) == set(EXPECTED_RESTART_SERVICES)
    details_match = service_set_matches and all(
        isinstance(observed.get(name), dict)
        and observed[name].get("port") == expected["port"]
        and observed[name].get("pid") == expected["pid"]
        for name, expected in EXPECTED_RESTART_SERVICES.items()
    )
    services = {
        name: int(observed[name]["pid"])
        for name in EXPECTED_RESTART_SERVICES
        if isinstance(observed.get(name), dict) and isinstance(observed[name].get("pid"), int)
    }
    ports = {
        name: int(observed[name]["port"])
        for name in EXPECTED_RESTART_SERVICES
        if isinstance(observed.get(name), dict) and isinstance(observed[name].get("port"), int)
    }
    return {
        "schema_version": 1,
        "change_id": str(change_id),
        "services": services,
        "ports": ports,
        "service_set_matches": service_set_matches,
        "pid_port_set_matches": bool(details_match),
        "manifest_valid": bool(details_match and change_id.strip()),
        "execution_authorized": False,
        "restart_allowed": False,
        "health_checks": dict(RESTART_HEALTH_CHECKS),
        "rollback_criteria": list(rollback_criteria or [
            "Either service fails its post-restart health check.",
            "A required listener is absent or owned by an unexpected PID.",
            "MCP gateway health or authenticated tools/list verification regresses.",
        ]),
        "note": "Planning only; explicit approval and a fresh exact PID/port snapshot are required.",
    }


def _safe_audit_text(value: Any, limit: int = 256) -> str:
    """Redact common credential forms before any caller-controlled text enters receipts."""
    text = str(value or "")
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", text)
    text = re.sub(r"(?i)\b(token|secret|password|authorization|api[_-]?key|dsn)\b\s*[:=]\s*[^,;\s]+", r"\1=[REDACTED]", text)
    text = re.sub(r"(?i)([?&](?:access_token|token|key|secret|password)=)[^&\s]+", r"\1[REDACTED]", text)
    text = re.sub(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b", "[REDACTED_JWT]", text)
    return text[:limit]


class ActionScope(str, Enum):
    EXTERNAL_TOKEN_PROVISION = "external_token.provision"
    SERVICE_RESTART = "service.restart"
    MCP_EXTERNAL_VERIFY = "mcp.external.verify"
    TRADING_DEMO_DISPATCH = "trading.demo.dispatch"
    TRADING_DEMO_PREFLIGHT = "trading.demo.preflight"
    TRADING_DEMO_FLATTEN = "trading.demo.flatten"
    TRADING_LIVE_DISPATCH = "trading.live.dispatch"
    DESKTOP_SCREENSHOT_CAPTURE = "desktop.screenshot.capture"


@dataclass
class ApprovalRecord:
    approval_id: str
    action: ActionScope
    scope: str
    environment: str  # "demo" | "live" | "infra" | "desktop"
    approver: str
    issued_at: datetime
    expires_at: datetime
    single_use: bool = True
    consumed: bool = False
    binding: Dict[str, Any] | None = None

    def is_valid(self, now: datetime) -> bool:
        if self.consumed and self.single_use:
            return False
        return now <= self.expires_at


def classify_external_mcp_failure(error_text: str) -> Dict[str, str]:
    """Classify transport-level failures without treating OAuth challenges as outages."""
    lower = (error_text or "").lower()
    if any(token in lower for token in ("err_name_not_resolved", "name_not_resolved", "nxdomain", "dns resolution", "getaddrinfo")):
        return {
            "category": "dns_resolution_failed",
            "diagnosis": "The configured hostname does not resolve; verify the current tunnel hostname before changing local services.",
        }
    if "connection_closed" in lower or "closed" in lower or "connection reset" in lower:
        return {
            "category": "tunnel_or_origin_connection_closed",
            "diagnostic_code": "tunnel_or_transport_closed",
            "diagnosis": "The external transport closed before an HTTP response; inspect the tunnel and origin independently. Do not enter an automatic restart loop.",
        }
    if "expired" in lower:
        return {
            "category": "dns_resolution_failed",
            "diagnosis": "The configured ephemeral Quick Tunnel hostname may have expired; resolve the current tunnel URL before changing local services.",
        }
    if "tls" in lower or "ssl" in lower or "certificate" in lower:
        return {
            "category": "tls_failure",
            "diagnosis": "TLS handshake or certificate validation failed on the external endpoint.",
        }
    if "502" in lower or "503" in lower or "unhealthy" in lower:
        return {
            "category": "local_origin_unhealthy",
            "diagnosis": "The external endpoint reports an unhealthy upstream; inspect loopback origin health and tunnel routing separately.",
        }
    return {
        "category": "tunnel_or_transport_closed",
        "diagnosis": "The external endpoint could not be reached; inspect DNS, tunnel transport, and local listeners independently.",
    }


def diagnose_external_mcp_endpoint(
    *,
    endpoint_url: str,
    dns_resolved: Optional[bool],
    local_health: Dict[str, bool],
    public_http_status: Optional[int] = None,
    transport_error: str = "",
) -> Dict[str, Any]:
    """Classify endpoint drift from independent DNS, loopback, HTTP, and transport observations.

    This function performs no network I/O and never restarts services. Callers supply
    sanitized probe results; bearer tokens and other credentials are never accepted.
    """
    from urllib.parse import urlparse

    parsed = urlparse(endpoint_url)
    host = (parsed.hostname or "").lower()
    tunnel_posture = classify_tunnel_posture(endpoint_url=endpoint_url)
    quick_tunnel = bool(tunnel_posture["ephemeral_hostname"])
    required_ports = REQUIRED_LOCAL_HEALTH_PORTS
    health = {str(key).rsplit(":", 1)[-1]: bool(value) for key, value in (local_health or {}).items()}
    unhealthy_ports = [port for port in required_ports if port in health and not health[port]]
    missing_ports = [port for port in required_ports if port not in health]
    local_origin_healthy = not unhealthy_ports and not missing_ports

    if unhealthy_ports:
        category = "local_origin_unhealthy"
        diagnosis = "One or more required loopback services are unhealthy; repair the local origin before investigating public routing."
    elif dns_resolved is False:
        category = "dns_resolution_failed"
        diagnosis = "The endpoint hostname does not resolve; a Quick Tunnel hostname may have rotated or expired. Update the client endpoint only after confirming the active tunnel URL."
    elif public_http_status == 401 and local_origin_healthy:
        category = "expected_oauth_challenge"
        diagnosis = "The public MCP endpoint is reachable and correctly challenged an unauthenticated request; complete OAuth and retry with a Bearer token."
    elif transport_error:
        failure = classify_external_mcp_failure(transport_error)
        category = failure.get("diagnostic_code", failure["category"])
        diagnosis = failure["diagnosis"]
    elif public_http_status is not None and 200 <= public_http_status < 300:
        category = "public_endpoint_reachable"
        diagnosis = "The public endpoint returned a successful HTTP response; authenticated MCP discovery is still a separate check."
    elif public_http_status is not None:
        category = "external_http_error"
        diagnosis = f"The public endpoint returned HTTP {public_http_status}; inspect its response and upstream health."
    elif missing_ports:
        category = "local_health_incomplete"
        diagnosis = (
            "A complete local health snapshot for ports "
            f"{', '.join(REQUIRED_LOCAL_HEALTH_PORTS[:-1])}, and {REQUIRED_LOCAL_HEALTH_PORTS[-1]} "
            "is required before interpreting the public response."
        )
    else:
        category = "external_endpoint_unverified"
        diagnosis = "No conclusive public HTTP or transport result was supplied."

    return {
        "category": category,
        "diagnosis": diagnosis,
        "endpoint_host": host,
        "dns_resolved": dns_resolved,
        "local_origin_healthy": local_origin_healthy,
        "local_health": health,
        "unhealthy_ports": unhealthy_ports,
        "missing_ports": missing_ports,
        "public_http_status": public_http_status,
        "unauthenticated_401_is_expected": category == "expected_oauth_challenge",
        "quick_tunnel": quick_tunnel,
        "named_tunnel_recommended": bool(tunnel_posture["named_tunnel_recommended"]),
        "tunnel_posture": tunnel_posture,
        "tunnel_recommendation": tunnel_posture["recommendation"],
        "auto_restart": False,
    }


def classify_tunnel_posture(
    *,
    endpoint_url: str,
    named_tunnel_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Classify a public hostname and optionally validate a sanitized named-tunnel config."""
    from urllib.parse import urlparse

    import ntpath

    host = (urlparse(endpoint_url).hostname or "").lower()
    quick = host.endswith(".trycloudflare.com")
    config = named_tunnel_config or {}
    ingress = config.get("ingress") if isinstance(config, dict) else None
    matching_routes = [
        row for row in (ingress or [])
        if isinstance(row, dict) and str(row.get("hostname", "")).lower() == host
    ]
    route_ok = any(
        str(row.get("service", "")).strip().lower() in (
            f"http://127.0.0.1:{NIBLIT_BRAIN_PORT}",
            f"http://localhost:{NIBLIT_BRAIN_PORT}",
        )
        for row in matching_routes
    )
    tunnel_value = str(config.get("tunnel", "")).strip() if isinstance(config, dict) else ""
    tunnel_id_present = bool(re.fullmatch(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        tunnel_value,
    ))
    credentials_path = str(
        (config.get("credentials-file") or config.get("credentials_file") or "")
        if isinstance(config, dict) else ""
    ).strip()
    credentials_file_configured = bool(
        credentials_path and ntpath.isabs(credentials_path)
        and ntpath.splitdrive(credentials_path)[0].lower() == "d:"
    )
    catch_all_configured = bool(
        isinstance(ingress, list) and ingress and isinstance(ingress[-1], dict)
        and not ingress[-1].get("hostname")
        and str(ingress[-1].get("service", "")).strip().lower() == "http_status:404"
    )
    named_verified = bool(
        not quick and tunnel_id_present and credentials_file_configured
        and route_ok and catch_all_configured
    )
    return {
        "hostname": host,
        "tunnel_type": "quick" if quick else ("named" if named_verified else "custom_hostname_unverified"),
        "ephemeral_hostname": quick,
        "named_tunnel_configured": named_verified,
        "named_tunnel_recommended": quick or not named_verified,
        "tunnel_id_configured": tunnel_id_present,
        "credentials_file_configured": credentials_file_configured,
        "ingress_matches_gemini_origin": route_ok,
        "catch_all_ingress_configured": catch_all_configured,
        "cloudflared_modified": False,
        "recommendation": (
            f"Migrate to a named tunnel with stable DNS and ingress to 127.0.0.1:{NIBLIT_BRAIN_PORT}."
            if quick or not named_verified else
            "Named tunnel configuration matches the Gemini MCP origin; verify Cloudflare DNS and tunnel runtime separately."
        ),
    }


def verify_authenticated_mcp_handshake(
    *,
    endpoint_url: str,
    public_health_status: Optional[int],
    unauthenticated_mcp_status: Optional[int],
    www_authenticate: str = "",
    authenticated_probe: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Separate public OAuth challenge from authenticated MCP tools/list and read-only status.

    The optional probe owns credential retrieval and transmission. This function accepts
    no token, never logs probe payloads, and returns only booleans and a tool count.
    """
    from urllib.parse import urlparse

    challenge = str(www_authenticate or "")
    metadata_advertised = "resource_metadata=" in challenge.lower()
    base = {
        "endpoint_host": urlparse(endpoint_url).hostname or "",
        "public_endpoint_reachable": public_health_status == 200,
        "unauthenticated_status": unauthenticated_mcp_status,
        "oauth_challenge_observed": unauthenticated_mcp_status == 401,
        "www_authenticate_present": bool(challenge),
        "protected_resource_metadata_advertised": metadata_advertised,
        "authenticated": False,
        "tools_list_verified": False,
        "system_status_verified": False,
        "tool_count": 0,
        "auto_restart": False,
    }
    if authenticated_probe is None:
        base["status"] = "oauth_handshake_pending" if unauthenticated_mcp_status == 401 else "authenticated_probe_not_supplied"
        return base
    try:
        result = authenticated_probe()
        if not isinstance(result, dict):
            raise TypeError("authenticated MCP probe must return a mapping")
        tools = result.get("tools")
        system_status = result.get("system_status")
        tool_names = [item.get("name") for item in tools if isinstance(item, dict)] if isinstance(tools, list) else []
        tools_ok = isinstance(tools, list) and all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in tools)
        status_tool_advertised = "niblit_system_status" in tool_names
        status_ok = isinstance(system_status, dict) and bool(system_status)
        base.update({
            "authenticated": bool(result.get("authenticated", True)) and tools_ok and status_tool_advertised and status_ok,
            "tools_list_verified": tools_ok,
            "system_status_tool_advertised": status_tool_advertised,
            "system_status_verified": status_ok,
            "tool_count": len(tools) if tools_ok else 0,
        })
        base["status"] = "authenticated_mcp_verified" if base["authenticated"] else "authenticated_mcp_incomplete"
    except Exception as exc:
        base["status"] = "authenticated_probe_failed"
        base["probe_error_type"] = type(exc).__name__
    return base


def _synchronized(method):
    """Serialize approval validation/consumption and audit updates per engine instance."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class GovernedWorkflowEngine:
    """Core authority with thread-safe approvals and optional durable, hash-chained storage."""

    def __init__(self, storage_path: Optional[str | Path] = None) -> None:
        self._lock = threading.RLock()
        self._approvals: Dict[str, ApprovalRecord] = {}
        self._audit_log: List[Dict[str, Any]] = []
        self._audit_head = GENESIS_HASH
        self._ledger = DurableGovernedLedger(storage_path) if storage_path is not None else None
        if self._ledger is not None:
            for item in self._ledger.load_approvals():
                try:
                    parsed_action: Any = ActionScope(item["action"])
                except ValueError:
                    parsed_action = str(item["action"])
                record = ApprovalRecord(
                    approval_id=item["approval_id"],
                    action=parsed_action,
                    scope=item["scope"],
                    environment=item["environment"],
                    approver=item["approver"],
                    issued_at=datetime.fromisoformat(item["issued_at"]),
                    expires_at=datetime.fromisoformat(item["expires_at"]),
                    single_use=bool(item["single_use"]),
                    consumed=bool(item["consumed"]),
                    binding=item.get("binding"),
                )
                self._approvals[record.approval_id] = record
            self._audit_log = self._ledger.read_audit()
            self._audit_head = self._ledger.verify_audit_chain(raise_on_error=True)["head_hash"]

    @staticmethod
    def _approval_payload(record: ApprovalRecord) -> Dict[str, Any]:
        return {
            "approval_id": record.approval_id,
            "action": getattr(record.action, "value", str(record.action)),
            "scope": record.scope,
            "environment": record.environment,
            "approver": record.approver,
            "issued_at": record.issued_at.isoformat(),
            "expires_at": record.expires_at.isoformat(),
            "single_use": record.single_use,
            "binding": record.binding or {},
        }

    def _consume_approval(self, approval: ApprovalRecord) -> bool:
        if approval.action in {ActionScope.TRADING_DEMO_DISPATCH, ActionScope.TRADING_LIVE_DISPATCH}:
            raise RuntimeError("broker approvals are consumed only by Niblit Core")
        if not approval.single_use:
            return True
        if approval.consumed:
            return False
        if self._ledger is not None and not self._ledger.consume_approval(approval.approval_id):
            approval.consumed = True
            return False
        approval.consumed = True
        return True

    @_synchronized
    def verify_audit_chain(self) -> Dict[str, Any]:
        with self._lock:
            if self._ledger is not None:
                return self._ledger.verify_audit_chain()
            previous = GENESIS_HASH
            for sequence, entry in enumerate(self._audit_log, start=1):
                payload = {key: value for key, value in entry.items() if key not in {"prev_hash", "entry_hash"}}
                expected = calculate_entry_hash(previous, payload)
                if entry.get("prev_hash") != previous or entry.get("entry_hash") != expected:
                    return {"valid": False, "records": len(self._audit_log), "failed_sequence": sequence, "head_hash": previous}
                previous = entry["entry_hash"]
            return {"valid": True, "records": len(self._audit_log), "failed_sequence": None, "head_hash": previous}

    @_synchronized
    def issue_approval(
        self,
        *,
        action: ActionScope,
        scope: str,
        environment: str,
        approver: str,
        ttl_seconds: int = 120,
        single_use: bool = True,
        binding: Optional[Dict[str, Any]] = None,
        now: Optional[datetime] = None,
    ) -> ApprovalRecord:
        if action in {ActionScope.TRADING_DEMO_DISPATCH, ActionScope.TRADING_LIVE_DISPATCH}:
            raise RuntimeError("broker approvals are issued only by Niblit Core")
        ts = now or datetime.now(timezone.utc)
        rec = ApprovalRecord(
            approval_id=f"apr_{uuid.uuid4().hex[:12]}",
            action=action,
            scope=scope,
            environment=environment,
            approver=approver,
            issued_at=ts,
            expires_at=ts + timedelta(seconds=ttl_seconds),
            single_use=single_use,
            consumed=False,
            binding=deepcopy(binding or {}),
        )
        self._approvals[rec.approval_id] = rec
        if self._ledger is not None:
            self._ledger.save_approval(self._approval_payload(rec), consumed=False)
        return deepcopy(rec)

    def _record_audit(
        self,
        *,
        actor: str,
        action: ActionScope,
        scope: str,
        approval_reference: Optional[str],
        result: str,
        correlation_id: str,
        detail: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        entry = {
            "actor": _safe_audit_text(actor),
            "action": action.value,
            "scope": _safe_audit_text(scope),
            "approval_reference": _safe_audit_text(approval_reference or "none"),
            "timestamp": (now or datetime.now(timezone.utc)).isoformat(),
            "result": _safe_audit_text(result),
            "correlation_id": _safe_audit_text(correlation_id),
            # The dispatch receipt carries the MCS evidence, so it needs room
            # for the trace id, bar close, invalidation, band and broker fill.
            "detail": _safe_audit_text(detail or "", limit=4096),
        }
        if self._ledger is not None:
            stored = self._ledger.append_audit(entry)
        else:
            digest = calculate_entry_hash(self._audit_head, entry)
            stored = {**entry, "prev_hash": self._audit_head, "entry_hash": digest}
        self._audit_head = stored["entry_hash"]
        self._audit_log.append(deepcopy(stored))
        return deepcopy(stored)

    @_synchronized
    def provision_external_token(
        self,
        *,
        actor: str,
        approval_id: Optional[str],
        service_identity: str,
        token_present_fn: Callable[[str], bool],
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        corr_id = f"corr_{uuid.uuid4().hex[:12]}"
        approval = self._approvals.get(approval_id or "")
        if (
            approval is None
            or approval.action != ActionScope.EXTERNAL_TOKEN_PROVISION
            or not approval.is_valid(ts)
        ):
            receipt = self._record_audit(
                actor=actor,
                action=ActionScope.EXTERNAL_TOKEN_PROVISION,
                scope=f"token:{service_identity}",
                approval_reference=approval_id,
                result="rejected_missing_or_invalid_approval",
                correlation_id=corr_id,
                now=ts,
            )
            return {"provisioned": False, "token_present": False, "receipt": receipt}

        present = bool(token_present_fn(service_identity))
        if approval.single_use and not self._consume_approval(approval):
            receipt = self._record_audit(actor=actor, action=ActionScope.EXTERNAL_TOKEN_PROVISION, scope=f"token:{service_identity}", approval_reference=approval_id, result="rejected_concurrent_or_replayed_approval", correlation_id=corr_id, now=ts)
            return {"provisioned": False, "token_present": False, "receipt": receipt}
        receipt = self._record_audit(
            actor=actor,
            action=ActionScope.EXTERNAL_TOKEN_PROVISION,
            scope=f"token:{service_identity}",
            approval_reference=approval.approval_id,
            result="verified_present" if present else "missing_external_token",
            correlation_id=corr_id,
            detail="secret_value_redacted",
            now=ts,
        )
        return {"provisioned": present, "token_present": present, "receipt": receipt}

    @_synchronized
    def execute_service_restart(
        self,
        *,
        actor: str,
        approval_id: Optional[str],
        approved_plan: Dict[str, Any],
        actual_services: Dict[str, int],
        actual_service_ports: Dict[str, int],
        restart_fn: Callable[[Dict[str, Any]], bool],
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        corr_id = f"corr_{uuid.uuid4().hex[:12]}"
        approval = self._approvals.get(approval_id or "")
        expected_pids = {name: details["pid"] for name, details in EXPECTED_RESTART_SERVICES.items()}
        expected_ports = {name: details["port"] for name, details in EXPECTED_RESTART_SERVICES.items()}
        if (
            approval is None
            or approval.action != ActionScope.SERVICE_RESTART
            or not approval.is_valid(ts)
            or approval.binding != approved_plan
            or approved_plan.get("manifest_valid") is not True
            or approved_plan.get("execution_authorized") is not True
            or approved_plan.get("restart_allowed") is not True
            or approved_plan.get("services") != expected_pids
            or approved_plan.get("ports") != expected_ports
        ):
            receipt = self._record_audit(
                actor=actor,
                action=ActionScope.SERVICE_RESTART,
                scope="service_restart",
                approval_reference=approval_id,
                result="rejected_missing_or_mismatched_approval",
                correlation_id=corr_id,
                now=ts,
            )
            return {"restarted": False, "receipt": receipt}

        planned_services = approved_plan.get("services") or {}
        planned_ports = approved_plan.get("ports") or {}
        if planned_services != actual_services or planned_ports != actual_service_ports:
            receipt = self._record_audit(
                actor=actor,
                action=ActionScope.SERVICE_RESTART,
                scope="service_restart",
                approval_reference=approval.approval_id,
                result="rejected_service_state_mismatch",
                correlation_id=corr_id,
                detail="live_services_differ_from_approved_plan",
                now=ts,
            )
            return {"restarted": False, "receipt": receipt}

        if approval.single_use and not self._consume_approval(approval):
            receipt = self._record_audit(actor=actor, action=ActionScope.SERVICE_RESTART, scope="service_restart", approval_reference=approval_id, result="rejected_concurrent_or_replayed_approval", correlation_id=corr_id, now=ts)
            return {"restarted": False, "receipt": receipt}
        ok = bool(restart_fn(approved_plan))
        receipt = self._record_audit(
            actor=actor,
            action=ActionScope.SERVICE_RESTART,
            scope="service_restart",
            approval_reference=approval.approval_id,
            result="restarted" if ok else "restart_failed",
            correlation_id=corr_id,
            now=ts,
        )
        return {"restarted": ok, "receipt": receipt}

    @_synchronized
    def verify_mcp_connectivity(
        self,
        *,
        actor: str,
        approval_id: Optional[str],
        local_health_fn: Callable[[], Dict[str, bool]],
        external_probe_fn: Callable[[], Dict[str, Any]],
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        corr_id = f"corr_{uuid.uuid4().hex[:12]}"
        local_health = local_health_fn()
        approval = self._approvals.get(approval_id or "")
        if (
            approval is None
            or approval.action != ActionScope.MCP_EXTERNAL_VERIFY
            or not approval.is_valid(ts)
        ):
            receipt = self._record_audit(
                actor=actor,
                action=ActionScope.MCP_EXTERNAL_VERIFY,
                scope="mcp_connectivity",
                approval_reference=approval_id,
                result="rejected_missing_or_invalid_approval",
                correlation_id=corr_id,
                now=ts,
            )
            return {"local_health": local_health, "external_ok": False, "receipt": receipt}

        if approval.single_use and not self._consume_approval(approval):
            receipt = self._record_audit(actor=actor, action=ActionScope.MCP_EXTERNAL_VERIFY, scope="mcp_connectivity", approval_reference=approval_id, result="rejected_concurrent_or_replayed_approval", correlation_id=corr_id, now=ts)
            return {"local_health": local_health, "external_ok": False, "receipt": receipt}
        ext = external_probe_fn()
        ext_ok = bool(ext.get("ok", False))
        diag = None if ext_ok else classify_external_mcp_failure(str(ext.get("error", "")))
        receipt = self._record_audit(
            actor=actor,
            action=ActionScope.MCP_EXTERNAL_VERIFY,
            scope="mcp_connectivity",
            approval_reference=approval.approval_id,
            result="external_verified" if ext_ok else f"external_failed:{diag['category']}",
            correlation_id=corr_id,
            now=ts,
        )
        return {
            "local_health": local_health,
            "external_ok": ext_ok,
            "diagnosis": diag,
            "auto_restarted": False,
            "receipt": receipt,
        }

    @_synchronized
    def execute_order_dispatch(
        self,
        *,
        actor: str,
        environment: str,
        approval_id: Optional[str],
        order_request: Dict[str, Any],
        precheck_fn: Callable[[Dict[str, Any]], bool],
        dispatch_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
        reconcile_fn: Callable[[str], Dict[str, Any]],
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        if environment in {"demo", "live"}:
            raise RuntimeError("Cloud-local broker dispatch is disabled; Niblit Core owns approval consumption and leases")
        ts = now or datetime.now(timezone.utc)
        corr_id = f"corr_{uuid.uuid4().hex[:12]}"
        expected_action = (
            ActionScope.TRADING_LIVE_DISPATCH
            if environment == "live"
            else ActionScope.TRADING_DEMO_DISPATCH
        )
        scope = "Live order dispatch" if environment == "live" else "Demo order dispatch"

        if environment not in ("demo", "live"):
            receipt = self._record_audit(
                actor=actor,
                action=expected_action,
                scope=scope,
                approval_reference=approval_id,
                result="rejected_invalid_environment",
                correlation_id=corr_id,
                detail="backend_default=paper; explicit demo or live environment required",
                now=ts,
            )
            return {
                "dispatched": False,
                "backend_default": DEFAULT_TRADING_BACKEND,
                "excluded_position_id": PROTECTED_POSITION_ID,
                "receipt": receipt,
            }

        if str(order_request.get("position_id", "")) == PROTECTED_POSITION_ID:
            receipt = self._record_audit(
                actor=actor,
                action=expected_action,
                scope=scope,
                approval_reference=approval_id,
                result="rejected_protected_position",
                correlation_id=corr_id,
                detail=f"position {PROTECTED_POSITION_ID} is excluded",
                now=ts,
            )
            return {
                "dispatched": False,
                "backend_default": DEFAULT_TRADING_BACKEND,
                "excluded_position_id": PROTECTED_POSITION_ID,
                "receipt": receipt,
            }

        approval = self._approvals.get(approval_id or "")
        if (
            approval is None
            or approval.action != expected_action
            or approval.environment != environment
            or not approval.is_valid(ts)
            or approval.binding != order_request
        ):
            receipt = self._record_audit(
                actor=actor,
                action=expected_action,
                scope=scope,
                approval_reference=approval_id,
                result="rejected_missing_or_mismatched_approval",
                correlation_id=corr_id,
                now=ts,
            )
            return {
                "dispatched": False,
                "backend_default": DEFAULT_TRADING_BACKEND,
                "excluded_position_id": PROTECTED_POSITION_ID,
                "receipt": receipt,
            }

        if not precheck_fn(order_request):
            receipt = self._record_audit(
                actor=actor,
                action=expected_action,
                scope=scope,
                approval_reference=approval.approval_id,
                result="rejected_precheck_failed",
                correlation_id=corr_id,
                now=ts,
            )
            return {
                "dispatched": False,
                "backend_default": DEFAULT_TRADING_BACKEND,
                "excluded_position_id": PROTECTED_POSITION_ID,
                "receipt": receipt,
            }

        if approval.single_use and not self._consume_approval(approval):
            receipt = self._record_audit(actor=actor, action=expected_action, scope=scope, approval_reference=approval_id, result="rejected_concurrent_or_replayed_approval", correlation_id=corr_id, now=ts)
            return {"dispatched": False, "backend_default": DEFAULT_TRADING_BACKEND, "excluded_position_id": PROTECTED_POSITION_ID, "receipt": receipt}

        try:
            broker_res = dispatch_fn(order_request)
            receipt = self._record_audit(
                actor=actor,
                action=expected_action,
                scope=scope,
                approval_reference=approval.approval_id,
                result="dispatched",
                correlation_id=corr_id,
                now=ts,
            )
            return {
                "dispatched": True,
                "backend_default": DEFAULT_TRADING_BACKEND,
                "excluded_position_id": PROTECTED_POSITION_ID,
                "broker_result": broker_res,
                "receipt": receipt,
            }
        except TimeoutError:
            reconciled = reconcile_fn(corr_id)
            receipt = self._record_audit(
                actor=actor,
                action=expected_action,
                scope=scope,
                approval_reference=approval.approval_id,
                result="reconciled_after_timeout",
                correlation_id=corr_id,
                detail=f"reconciled_status={reconciled.get('status', 'unknown')}",
                now=ts,
            )
            return {
                "dispatched": bool(reconciled.get("executed", False)),
                "backend_default": DEFAULT_TRADING_BACKEND,
                "excluded_position_id": PROTECTED_POSITION_ID,
                "reconciled": reconciled,
                "receipt": receipt,
            }

    @_synchronized
    def execute_screenshot_capture(
        self,
        *,
        actor: str,
        approval_id: Optional[str],
        capture_request: Dict[str, Any],
        capture_fn: Callable[[Dict[str, Any]], str],
        now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        ts = now or datetime.now(timezone.utc)
        corr_id = f"corr_{uuid.uuid4().hex[:12]}"
        storage_path = str(capture_request.get("storage_path", ""))
        mode = str(capture_request.get("mode", ""))
        if not storage_path.upper().startswith("D:\\") or mode not in {"ui", "terminal", "both"}:
            receipt = self._record_audit(
                actor=actor,
                action=ActionScope.DESKTOP_SCREENSHOT_CAPTURE,
                scope="desktop_screenshot",
                approval_reference=approval_id,
                result="rejected_invalid_capture_scope",
                correlation_id=corr_id,
                now=ts,
            )
            return {"captured": False, "status": "rejected_invalid_capture_scope", "receipt": receipt}

        approval = self._approvals.get(approval_id or "")
        if (
            approval is None
            or approval.action != ActionScope.DESKTOP_SCREENSHOT_CAPTURE
            or not approval.is_valid(ts)
            or approval.binding != capture_request
        ):
            receipt = self._record_audit(
                actor=actor,
                action=ActionScope.DESKTOP_SCREENSHOT_CAPTURE,
                scope="desktop_screenshot",
                approval_reference=approval_id,
                result="approval_required",
                correlation_id=corr_id,
                now=ts,
            )
            return {"captured": False, "status": "approval_required", "receipt": receipt}

        if approval.single_use and not self._consume_approval(approval):
            receipt = self._record_audit(actor=actor, action=ActionScope.DESKTOP_SCREENSHOT_CAPTURE, scope="desktop_screenshot", approval_reference=approval_id, result="rejected_concurrent_or_replayed_approval", correlation_id=corr_id, now=ts)
            return {"captured": False, "status": "approval_required", "receipt": receipt}
        saved_path = capture_fn(capture_request)
        receipt = self._record_audit(
            actor=actor,
            action=ActionScope.DESKTOP_SCREENSHOT_CAPTURE,
            scope="desktop_screenshot",
            approval_reference=approval.approval_id,
            result="captured",
            correlation_id=corr_id,
            now=ts,
        )
        return {"captured": True, "status": "captured", "saved_path": saved_path, "receipt": receipt}

    @property
    def audit_log(self) -> List[Dict[str, Any]]:
        """Return detached receipt copies so callers cannot mutate the internal audit ledger."""
        with self._lock:
            if self._ledger is not None:
                return self._ledger.read_audit()
            return deepcopy(self._audit_log)


def build_end_to_end_gate_readiness(
    *,
    external_token_present: bool = False,
    restart_approved: bool = False,
    approved_restart_plan: Optional[Dict[str, int]] = None,
    live_services: Optional[Dict[str, int]] = None,
    local_health: Optional[Dict[str, bool]] = None,
    external_mcp_ok: bool = False,
    external_mcp_error: str = "",
    external_endpoint_url: str = "",
    external_dns_resolved: Optional[bool] = None,
    external_http_status: Optional[int] = None,
    external_transport_error: str = "",
    demo_profile_eligible: Optional[bool] = None,
    demo_order_approved: bool = False,
    live_order_approved: bool = False,
    ui_launch_approved: bool = False,
    screenshot_capture_approved: bool = False,
    release_manifest: Optional[Dict[str, Any]] = None,
    release_manifest_status: str = "",
) -> Dict[str, Any]:
    """Return a deterministic end-to-end readiness summary without reading secrets or mutating state.

    Demo readiness follows the same rule as governed-mode capabilities: it comes
    from the configured Core demo profile (``profile_status``) and nothing else.
    A locally installed or connected MT5 terminal is not a verified account, so
    the function takes no terminal state at all; the result cannot change with
    whichever terminal this host has open. Funded execution stays disabled in
    this build regardless of approval.
    """
    from app.trading.demo_verification import profile_status

    demo_profile_issues: List[str] = []
    if demo_profile_eligible is None:
        try:
            profile = profile_status()
            demo_profile_eligible = bool(profile.get("eligible"))
            demo_profile_issues = list(profile.get("issues") or [])[:12]
        except Exception:  # noqa: BLE001 - an unreadable profile is simply not eligible
            demo_profile_eligible = False
            demo_profile_issues = ["profile_status_unavailable"]

    plan = dict(approved_restart_plan or EXPECTED_RESTART_PLAN)
    live = dict(live_services or {})
    plan_matches_live = bool(live) and plan == live
    restart_ready = bool(external_token_present and restart_approved and plan_matches_live)

    if external_endpoint_url:
        ext_diag = diagnose_external_mcp_endpoint(
            endpoint_url=external_endpoint_url,
            dns_resolved=external_dns_resolved,
            local_health=dict(local_health or {}),
            public_http_status=external_http_status,
            transport_error=external_transport_error or external_mcp_error,
        )
    else:
        ext_diag = (
            None
            if external_mcp_ok
            else classify_external_mcp_failure(external_transport_error or external_mcp_error or "CONNECTION_CLOSED")
        )

    manifest = dict(release_manifest or {})
    # A readiness answer must not depend on which machine is asking, so the
    # manifest is only ever loaded from a configured path and the absence of
    # one is reported explicitly instead of silently reading a host drive.
    manifest_status = (release_manifest_status or "").strip() or (
        "loaded" if manifest else "not_configured"
    )
    manifest_ok = (
        manifest.get("backend_default") == DEFAULT_TRADING_BACKEND
        and manifest.get("dispatched_default") is False
        and manifest.get("excluded_position_id") == PROTECTED_POSITION_ID
    ) if manifest else False

    return {
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "gates": {
            "external_token_and_restart": {
                "token_present": bool(external_token_present),
                "restart_approved": bool(restart_approved),
                "plan_matches_live": plan_matches_live,
                "ready": restart_ready,
                "local_health": dict(
                    local_health
                    or {
                        str(NIBLIT_CORE_PORT): False,
                        str(NIBLIT_MCP_GATEWAY_PORT): False,
                    }
                ),
                "external_mcp_ok": bool(external_mcp_ok),
                "external_endpoint_url": external_endpoint_url,
                "external_diagnosis": ext_diag,
                "named_tunnel_recommended": bool(ext_diag and ext_diag.get("named_tunnel_recommended", False)),
                "auto_restart": False,
            },
            "trading_order_dispatch": {
                "demo_profile_eligible": bool(demo_profile_eligible),
                "demo_profile_issues": demo_profile_issues,
                "demo_order_approved": bool(demo_order_approved),
                "live_order_approved": bool(live_order_approved),
                "ready_demo": bool(demo_profile_eligible and demo_order_approved),
                "ready_live": False,
                "live_blocker": "funded_execution_not_enabled",
                "excluded_position_id": PROTECTED_POSITION_ID,
            },
            "ui_launch_and_screenshot": {
                "ui_launch_approved": bool(ui_launch_approved),
                "screenshot_capture_approved": bool(screenshot_capture_approved),
                "ui_exe_configured": bool((os.environ.get(UI_EXE_ENV) or "").strip()),
            },
        },
        "release_manifest_ok": manifest_ok,
        "release_manifest_status": manifest_status,
    }


_GOVERNED_ENGINE: Optional[GovernedWorkflowEngine] = None
_GOVERNED_ENGINE_LOCK = threading.Lock()


def get_governed_workflow_engine() -> GovernedWorkflowEngine:
    """Return the Core singleton backed by the D:-resident durable approval/audit ledger."""
    global _GOVERNED_ENGINE
    if _GOVERNED_ENGINE is None:
        with _GOVERNED_ENGINE_LOCK:
            if _GOVERNED_ENGINE is None:
                _GOVERNED_ENGINE = GovernedWorkflowEngine(
                    storage_path=r"D:\NiblitAIOS\data\governed-workflows\governed-ledger.sqlite3"
                )
    return _GOVERNED_ENGINE


def build_edge_and_tunnel_readiness(
    *,
    public_url_path: str = r"D:\NiblitAIOS\data\gemini-mcp\public-url.txt",
    restart_plan_path: str = r"D:\NiblitAIOS\integrations\freebuff\docs\core-gateway-restart-plan.review.json",
    edge_ports: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Summarize local edge listeners, staged tunnel URL, and remote activation readiness without reading secrets."""
    import json
    import os
    import shutil
    import socket
    from pathlib import Path

    ports = dict(
        edge_ports
        or dict(DEFAULT_EDGE_PORTS)
    )
    listeners: Dict[str, bool] = {}
    for name, port in ports.items():
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.25):
                listeners[name] = True
        except OSError:
            listeners[name] = False

    pub_file = Path(public_url_path)
    staged_public_url = pub_file.read_text(encoding="utf-8").strip() if pub_file.is_file() else ""
    plan_file = Path(restart_plan_path)
    plan_status = "missing"
    if plan_file.is_file():
        try:
            plan_status = str(json.loads(plan_file.read_text(encoding="utf-8")).get("plan_status", "unknown"))
        except Exception:
            plan_status = "unreadable"

    return {
        "backend_default": DEFAULT_TRADING_BACKEND,
        "dispatched": False,
        "excluded_position_id": PROTECTED_POSITION_ID,
        "local_listeners": listeners,
        "staged_public_url": staged_public_url,
        "cloudflared_on_path": shutil.which("cloudflared") is not None,
        "restart_plan_status": plan_status,
        "external_token_present": bool(os.environ.get("NIBLIT_EXTERNAL_TOKEN", "").strip()),
        "restart_allowed": False,
        "auto_restart": False,
    }

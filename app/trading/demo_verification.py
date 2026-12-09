"""R16 Phase C/D — Core demo-session verification for Cloud.

Cloud's governed demo executor uses an in-process MetaTrader5 connector attached
to its dedicated portable terminal. This module does not initialize MetaTrader:
it asks Core for demo-account evidence and validates that response as untrusted
input before any operator control may be enabled. Core remains the authority for
the account evidence contract, approval consumption and execution lease.

Two failure modes are refused here:

* **an unavailable or unreachable Core demo gateway** — no verification, so
  execution stays disabled;
* **a gateway that is not actually demo** — ``environment != "demo"`` or
  ``funded_execution_enabled`` not exactly ``False``. A live or unstated account
  mode is never inferred from a label, a profile name or an environment
  variable; it is read from the gateway's own status response.

Profile *diagnostics* (``profile_status``) report only non-secret facts about
the configured Core profile path. Credentials, tokens and key material are
never read into a report or an API response.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from app.trading.mt5_governance import (  # single governance source
    CORE_DESK_TOKEN_ENV,
    CORE_DESK_URL_ENV,
    DEMO_SCHEMA_VERSIONS,
)

DEMO_PROFILE_ENV = "NIBLIT_EXNESS_DEMO_PROFILE"

# The demo adapters refuse an observation older than 15 seconds. Cloud applies
# the same ceiling so an operator cannot enable execution on a stale account.
MAX_OBSERVATION_AGE_SECONDS = 15.0
MAX_VERIFICATION_AGE_SECONDS = 120.0


@dataclass(frozen=True)
class AccountVerification:
    """A verified demo account identity, or an explicit failure to verify."""

    verified: bool
    reason: str = ""
    environment: str = ""
    broker: str = ""
    server: str = ""
    login: str = ""
    identity: str = ""
    gateway_id: str = ""
    funded_execution_enabled: bool = True
    observed_at: float = 0.0
    verified_at: float = 0.0
    source: str = ""

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.time() - self.verified_at) if self.verified_at else float("inf")

    def is_fresh(self) -> bool:
        return self.verified and self.age_seconds <= MAX_VERIFICATION_AGE_SECONDS

    def to_dict(self) -> dict[str, Any]:
        """Public view. Contains no token, key or credential material."""
        return {
            "verified": self.verified,
            "reason": self.reason,
            "environment": self.environment,
            "broker": self.broker,
            "server": self.server,
            "login": self.login,
            "identity": self.identity,
            "gateway_id": self.gateway_id,
            "funded_execution_enabled": self.funded_execution_enabled,
            "observed_at": self.observed_at,
            "verified_at": self.verified_at,
            "age_seconds": round(self.age_seconds, 3) if self.verified_at else None,
            "source": self.source,
        }


def _unverified(reason: str) -> AccountVerification:
    return AccountVerification(verified=False, reason=reason)


def _core_url() -> str:
    return (os.getenv(CORE_DESK_URL_ENV) or "").strip().rstrip("/")


def _core_token() -> str:
    return (os.getenv(CORE_DESK_TOKEN_ENV) or "").strip()


def _reason_from_error(exc: urllib.error.HTTPError) -> str:
    """Core's machine reason, or the bare HTTP status when there is none.

    A missing route and a disabled transport are different facts; flattening
    both to ``core_desk_http_503`` hid the real blocker from the operator.
    """
    try:
        body = json.loads(exc.read(4096).decode("utf-8"))
    except Exception:  # noqa: BLE001 - a non-JSON error body is just an HTTP status
        return f"core_desk_http_{exc.code}"
    detail = body.get("detail") if isinstance(body, Mapping) else None
    source = detail if isinstance(detail, Mapping) else body
    reason = str((source or {}).get("reason") or "")
    if re.fullmatch(r"[a-z0-9_:.-]{1,80}", reason):
        return "core_desk_rejected:" + reason
    return f"core_desk_http_{exc.code}"


def verify_demo_account(*, now: float | None = None) -> AccountVerification:
    """Ask Core for the demo session status and validate it strictly."""
    base = _core_url()
    token = _core_token()
    if not base:
        return _unverified("core_desk_url_not_configured")
    if len(token) < 32:
        return _unverified("core_desk_token_not_configured")

    request = urllib.request.Request(
        base + "/demo/status",
        headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10.0) as response:  # noqa: S310 - operator-configured Core origin
            raw = response.read(1_000_001)
    except urllib.error.HTTPError as exc:
        return _unverified(_reason_from_error(exc))
    except Exception as exc:
        return _unverified(f"core_desk_unavailable:{type(exc).__name__}")

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _unverified("core_desk_malformed_response")
    if not isinstance(payload, Mapping):
        return _unverified("core_desk_malformed_response")

    return validate_demo_status(payload, now=now)


def validate_demo_status(
    payload: Mapping[str, Any], *, now: float | None = None
) -> AccountVerification:
    """Validate an untrusted demo status payload against the demo contract."""
    clock = time.time() if now is None else float(now)

    schema = str(payload.get("schema_version") or "")
    if schema not in DEMO_SCHEMA_VERSIONS:
        return _unverified("unsupported_demo_schema")

    account = payload.get("account")
    if not isinstance(account, Mapping):
        return _unverified("account_binding_missing")

    environment = str(account.get("environment") or "")
    if environment != "demo":
        # Live and unstated modes are both refused. Broker mode is never
        # inferred from a profile name.
        return _unverified(f"environment_not_demo:{environment or 'unstated'}")

    funded = payload.get("funded_execution_enabled")
    if funded is not False:
        return _unverified("funded_execution_not_disabled")

    broker = str(account.get("broker") or "")
    server = str(account.get("server") or "")
    login = str(account.get("login") or "")
    identity = str(account.get("identity") or "")
    gateway_id = str(payload.get("gateway_id") or "")
    if not broker or not server or not login.isdigit() or not identity:
        return _unverified("account_binding_incomplete")
    if len(gateway_id) != 64:
        return _unverified("gateway_identity_invalid")

    observed_at = payload.get("observed_at")
    if isinstance(observed_at, bool) or not isinstance(observed_at, (int, float)):
        return _unverified("observation_time_missing")
    age = clock - float(observed_at)
    if not 0.0 <= age < MAX_OBSERVATION_AGE_SECONDS:
        return _unverified("observation_stale")

    return AccountVerification(
        verified=True,
        reason="demo_account_verified",
        environment=environment,
        broker=broker,
        server=server,
        login=login,
        identity=identity,
        gateway_id=gateway_id,
        funded_execution_enabled=False,
        observed_at=float(observed_at),
        verified_at=clock,
        source="niblit_core.demo_gateway",
    )


def _profile_digest(material: Mapping[str, Any]) -> str:
    """Stable digest of a profile's non-secret, host-independent shape.

    Equal demo configuration produces the same digest on any machine: absolute
    paths, the token file location and SSH key paths are excluded, so the value
    can appear in a readiness response without revealing host layout.
    """
    canonical = json.dumps(material, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def profile_status() -> dict[str, Any]:
    """Report the *existence and shape* of the Core demo profile.

    Secrets are not read. Only field presence, schema version, endpoint shape
    and the account's non-secret identity are reported, so an operator can see
    exactly which configuration step is missing. The configured path itself is
    never echoed: ``profile_digest`` identifies the configuration without
    reporting where this host happens to keep the file.
    """
    raw_path = (os.getenv(DEMO_PROFILE_ENV) or os.getenv("NIBLIT_MT5_DEMO_PROFILE") or "").strip()
    status: dict[str, Any] = {
        "configured": bool(raw_path),
        "profile_digest": "",
        "exists": False,
        "schema_version": "",
        "eligible": False,
        "issues": [],
        "account": {},
        "gateway_id_present": False,
        "token_file_configured": False,
        "ssh_peer_configured": False,
    }
    issues: list[str] = status["issues"]

    if not raw_path:
        issues.append("profile_path_not_configured")
        return status

    path = Path(raw_path)
    if not path.is_file():
        issues.append("profile_file_missing")
        return status
    status["exists"] = True

    try:
        raw = path.read_bytes()
    except OSError:
        issues.append("profile_unreadable")
        return status
    if len(raw) > 65536:
        issues.append("profile_too_large")
        return status

    try:
        profile = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        issues.append("profile_not_json")
        return status
    if not isinstance(profile, Mapping):
        issues.append("profile_not_object")
        return status

    expected = {"schema_version", "endpoint", "token_file", "gateway_id", "account", "ssh_peer"}
    extra = sorted(set(profile) - expected)
    missing = sorted(expected - set(profile))
    if extra:
        issues.append("unexpected_fields:" + ",".join(extra))
    if missing:
        issues.append("missing_fields:" + ",".join(missing))

    schema = str(profile.get("schema_version") or "")
    status["schema_version"] = schema
    if schema not in DEMO_SCHEMA_VERSIONS:
        issues.append("unsupported_schema")

    endpoint = str(profile.get("endpoint") or "")
    if endpoint:
        from urllib.parse import urlsplit

        parts = urlsplit(endpoint)
        loopback = parts.scheme == "http" and parts.hostname == "127.0.0.1" and bool(parts.port)
        status["endpoint"] = f"{parts.scheme}://{parts.hostname}:{parts.port}"
        if not loopback:
            issues.append("endpoint_not_pinned_loopback")
        if parts.username or parts.password:
            issues.append("endpoint_contains_credentials")

    account = profile.get("account")
    if isinstance(account, Mapping):
        # Non-secret identity only.
        status["account"] = {
            "environment": account.get("environment"),
            "broker": account.get("broker"),
            "server": account.get("server"),
            "login": account.get("login"),
            "identity": account.get("identity"),
        }
        if account.get("environment") != "demo":
            issues.append("account_not_demo")

    gateway = str(profile.get("gateway_id") or "")
    status["gateway_id_present"] = len(gateway) == 64
    if not status["gateway_id_present"]:
        issues.append("gateway_id_invalid")

    token_file = str(profile.get("token_file") or "")
    status["token_file_configured"] = bool(token_file)
    if token_file:
        if not Path(token_file).is_absolute():
            issues.append("token_file_not_absolute")
        # Presence only: the credential is never read here.
        if not Path(token_file).exists():
            issues.append("token_file_missing")

    peer = profile.get("ssh_peer")
    if isinstance(peer, Mapping):
        status["ssh_peer_configured"] = all(
            peer.get(key) for key in ("host", "user", "key_file", "known_hosts_file")
        )
        if not status["ssh_peer_configured"]:
            issues.append("ssh_peer_incomplete")
    else:
        issues.append("ssh_peer_missing")

    status["profile_digest"] = _profile_digest(
        {
            "schema_version": schema,
            "endpoint": status.get("endpoint", ""),
            "gateway_id": gateway,
            "account": status["account"],
        }
    )
    status["eligible"] = not issues
    return status


def demo_readiness() -> dict[str, Any]:
    """Combined operator-facing demo readiness, without any secret value."""
    profile = profile_status()
    verification = verify_demo_account()
    return {
        "profile": profile,
        "verification": verification.to_dict(),
        "core_desk_configured": bool(_core_url()),
        "ready": bool(profile.get("eligible")) and verification.verified,
    }

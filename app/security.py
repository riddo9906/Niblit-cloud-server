"""Service-to-service authentication for control-plane routers.

The trading router is not a public inference surface: it can create trade
intents and read portfolio state. It is therefore guarded by an explicit
FastAPI dependency attached in the router's dependency structure, so every
route on the router inherits the check instead of each handler remembering to
perform one.

Fail-closed: when no token is configured the router refuses every request with
``service_auth_unconfigured``. There is no anonymous fallback, because an
unconfigured secret must not silently become "no authentication required"
(CWE-1188: insecure default). The token itself is read only through
``app.config``, the single configuration owner.
"""

from __future__ import annotations

import hmac
import os

from fastapi import Header, Request

from app.config import get_config
from app.problem_details import Problem

SERVICE_TOKEN_ENV = "NIBLIT_TRADING_SERVICE_TOKEN"
MIN_TOKEN_LENGTH = 32
CORE_SERVICE_TOKEN_ENV = "NIBLIT_CORE_SERVICE_TOKEN"
#: In-process and local transports. ``testclient`` is Starlette's in-process
#: ASGI transport, which never leaves the machine.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _configured_token() -> str:
    # The live environment is authoritative (configuration is built from it), so
    # a token rotated in this process is honoured immediately instead of after
    # the cached configuration is rebuilt.
    for name in (SERVICE_TOKEN_ENV, "NIBLIT_TRADING_API_TOKEN"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return (getattr(get_config(), "trading_service_token", "") or "").strip()


def _extract(authorization: str | None, header_token: str | None) -> str:
    if header_token:
        return header_token.strip()
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    return ""


def _caller_is_loopback(request: Request) -> bool:
    client = getattr(request, "client", None)
    host = getattr(client, "host", "") if client is not None else ""
    return host in LOOPBACK_HOSTS


def require_trading_read_access(
    request: Request,
    authorization: str | None = Header(default=None),
    x_niblit_service_token: str | None = Header(default=None),
) -> str:
    """Router-level dependency for every ``/trading`` route.

    Read/observation access is granted to a loopback caller (the desktop and the
    Core process on the same machine) or to a caller presenting the service
    token. A remote caller without the token is refused even when no token has
    been configured, so an unset secret never means "anonymous allowed".
    """
    expected = _configured_token()
    supplied = _extract(authorization, x_niblit_service_token)
    if expected and supplied and hmac.compare_digest(supplied, expected):
        request.state.caller = "service"
        return "service"
    if _caller_is_loopback(request):
        request.state.caller = "loopback"
        return "loopback"
    if not expected:
        raise Problem(
            "service_auth_unconfigured",
            503,
            f"{SERVICE_TOKEN_ENV} is not set and the caller is not loopback.",
        )
    raise Problem(
        "service_auth_required",
        401,
        "A valid service token is required for remote access.",
        extension={"WWW-Authenticate": 'Bearer realm="niblit-trading"'},
    )


def require_trading_control_access(
    request: Request,
    authorization: str | None = Header(default=None),
    x_niblit_service_token: str | None = Header(default=None),
) -> str:
    """Control-plane dependency: a service token is always required.

    Used by every route that can cause work or change state (run a cycle,
    execute, pause/resume, request model reasoning). Loopback alone is not
    sufficient authority here.
    """
    return require_service_token(request, authorization, x_niblit_service_token)


def require_service_token(
    request: Request,
    authorization: str | None = Header(default=None),
    x_niblit_service_token: str | None = Header(default=None),
) -> str:
    """Dependency: authenticate a calling service and return its identity."""
    expected = _configured_token()
    if not expected:
        raise Problem(
            "service_auth_unconfigured",
            503,
            f"{SERVICE_TOKEN_ENV} is not set; the trading API refuses all requests "
            "rather than run unauthenticated.",
        )
    if len(expected) < MIN_TOKEN_LENGTH:
        raise Problem(
            "service_auth_misconfigured",
            503,
            f"{SERVICE_TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters.",
        )
    supplied = _extract(authorization, x_niblit_service_token)
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise Problem(
            "service_auth_required",
            401,
            "A valid service token is required for this endpoint.",
            extension={"WWW-Authenticate": 'Bearer realm="niblit-trading"'},
        )
    request.state.caller = "service"
    return "service"



def require_core_service_access(
    request: Request,
    authorization: str | None = Header(default=None),
    x_niblit_service_token: str | None = Header(default=None),
) -> str:
    """Allow loopback or the narrowly scoped Core-to-Cloud service identity."""
    expected = (os.getenv(CORE_SERVICE_TOKEN_ENV) or "").strip() or (
        getattr(get_config(), "core_service_token", "") or ""
    ).strip()
    supplied = _extract(authorization, x_niblit_service_token)
    if expected and len(expected) < MIN_TOKEN_LENGTH:
        if _caller_is_loopback(request):
            request.state.caller = "loopback"
            return "loopback"
        raise Problem(
            "core_service_auth_misconfigured",
            503,
            f"{CORE_SERVICE_TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters.",
        )
    if expected and supplied and hmac.compare_digest(supplied, expected):
        request.state.caller = "core"
        return "core"
    if _caller_is_loopback(request):
        request.state.caller = "loopback"
        return "loopback"
    if not expected:
        raise Problem(
            "core_service_auth_unconfigured",
            503,
            f"{CORE_SERVICE_TOKEN_ENV} is not set and the caller is not loopback.",
        )
    raise Problem(
        "core_service_auth_required",
        401,
        "A valid Core service token is required for this endpoint.",
        extension={"WWW-Authenticate": 'Bearer realm="niblit-core"'},
    )

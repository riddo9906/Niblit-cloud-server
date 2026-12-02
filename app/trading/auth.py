"""Authentication boundary for the trading API.

Trading routes consume intent, ticket and execution state, so they must never
be reachable anonymously. The boundary is fail-closed:

* no operator token configured  -> 503 ``trading_auth_not_configured``
* missing/invalid bearer token  -> 401 ``trading_auth_required``

No default, demo or hard-coded token exists. The token is supplied by the
operator through ``NIBLIT_TRADING_API_TOKEN`` (at least 32 characters) and is
compared in constant time. Authentication is evaluated by FastAPI before the
route handler runs, so an unauthorised request never consumes trading state.
"""

from __future__ import annotations

import os
import secrets

from fastapi import HTTPException, Request

TRADING_TOKEN_ENV = "NIBLIT_TRADING_API_TOKEN"
MIN_TOKEN_LENGTH = 32


def configured_trading_token() -> str:
    """Return the operator-configured trading token ("" when unset)."""
    return (os.getenv(TRADING_TOKEN_ENV) or "").strip()


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=401,
        detail={"error": "trading_auth_required", "message": detail},
        headers={"WWW-Authenticate": "Bearer"},
    )


async def require_trading_auth(request: Request) -> None:
    """FastAPI dependency enforcing the trading authentication boundary."""
    expected = configured_trading_token()
    if len(expected) < MIN_TOKEN_LENGTH:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "trading_auth_not_configured",
                "message": (
                    f"Trading API is disabled until {TRADING_TOKEN_ENV} is set to "
                    f"at least {MIN_TOKEN_LENGTH} characters"
                ),
            },
        )

    header = request.headers.get("authorization", "")
    scheme, _, credential = header.partition(" ")
    token = credential.strip()
    if scheme.lower() != "bearer" or not token:
        raise _unauthorized("A bearer trading token is required")
    if len(token) != len(expected) or not secrets.compare_digest(token, expected):
        raise _unauthorized("The supplied trading token is not valid")

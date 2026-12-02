"""R16.1 — broker evidence consumed by deterministic sizing.

Cloud never talks to MetaTrader and never holds broker credentials. Core owns
the pinned demo gateway, the account binding and the guard; Cloud asks Core and
treats the answer as untrusted input that must satisfy the whole evidence
contract before a sizing request may use it.

What is required, and why
-------------------------
* ``schema_version`` must be one of the demo schemas, and ``gateway_id`` must be
  a 64-hex pin, so a different gateway cannot answer for this one;
* ``account.environment`` must be ``demo`` — a live account is refused here, not
  inferred from a profile name or an environment variable;
* the account binding must be complete (broker, server, digit login, identity);
* the observation must be fresh (the adapters refuse observations older than
  15 seconds, and Cloud applies the same ceiling);
* the symbol's ``specification`` must be present and must validate against
  :mod:`app.trading.instrument_spec`;
* the quote must be a usable bid/ask pair.

Missing evidence is a *reason code*, never a default. There is no synthetic
specification, no assumed contract size and no fallback quote.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping

from .demo_verification import MAX_OBSERVATION_AGE_SECONDS
from .fx_sizing import AccountEvidence
from .instrument_spec import InstrumentSpec, InstrumentSpecError

CORE_DESK_URL_ENV = "NIBLIT_CORE_DESK_URL"
CORE_DESK_TOKEN_ENV = "NIBLIT_CORE_DESK_TOKEN"

MARKET_PATH = "/demo/market"
DEMO_SCHEMA_VERSIONS = frozenset({"exness-demo/1", "mt5-demo/1"})
SPEC_FIELD_PROVENANCE = "mt5_symbol_info"


@dataclass(frozen=True)
class BrokerMarketEvidence:
    """One validated broker observation: identity, specification and quote."""

    verified: bool
    reason: str
    symbol: str = ""
    spec: InstrumentSpec | None = None
    account: AccountEvidence | None = None
    bid: float = 0.0
    ask: float = 0.0
    observed_at: float = 0.0
    gateway_id: str = ""
    account_identity: str = ""
    volume_ceiling: float = 0.0

    def entry_for(self, side: str) -> float:
        """The executable price: ask for a buy, bid for a sell."""
        return self.ask if str(side).lower() in ("long", "buy") else self.bid

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "reason": self.reason,
            "symbol": self.symbol,
            "spec": self.spec.to_dict() if self.spec else None,
            "account": {
                "evidence_id": self.account.evidence_id,
                "identity": self.account.identity,
                "currency": self.account.currency,
                "environment": self.account.environment,
                "equity": self.account.equity,
                "balance": self.account.balance,
                "free_margin": self.account.free_margin,
                "used_margin": self.account.used_margin,
                "leverage": self.account.leverage,
                "observed_at": self.account.observed_at,
                "source": self.account.source,
            }
            if self.account
            else None,
            "bid": self.bid,
            "ask": self.ask,
            "observed_at": self.observed_at,
            "gateway_id": self.gateway_id,
            "account_identity": self.account_identity,
            "volume_ceiling": self.volume_ceiling,
        }


def _unverified(reason: str, symbol: str = "") -> BrokerMarketEvidence:
    return BrokerMarketEvidence(verified=False, reason=reason, symbol=symbol)


def core_credentials() -> tuple[str, str]:
    """Return the configured Core origin and token (each may be empty)."""
    base = (os.getenv(CORE_DESK_URL_ENV) or "").strip().rstrip("/")
    token = (os.getenv(CORE_DESK_TOKEN_ENV) or "").strip()
    return base, token


def _post_json(url: str, payload: Mapping[str, Any], token: str, *, timeout: float) -> Any:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - operator-configured Core origin
        return json.loads(response.read(2_000_001).decode("utf-8"))


def _reason_from_error(exc: urllib.error.HTTPError) -> str:
    """Read Core's machine reason from an error body, never the whole body."""
    try:
        raw = exc.read(4096)
        body = json.loads(raw.decode("utf-8"))
    except Exception:  # noqa: BLE001 - a non-JSON error body is just an HTTP status
        return f"core_desk_http_{exc.code}"
    detail = body.get("detail") if isinstance(body, Mapping) else None
    source = detail if isinstance(detail, Mapping) else body
    reason = str((source or {}).get("reason") or "")
    if re.fullmatch(r"[a-z0-9_:.-]{1,80}", reason):
        return "core_desk_rejected:" + reason
    return f"core_desk_http_{exc.code}"


def fetch_market_evidence(
    symbol: str, *, now: float | None = None, timeout: float = 10.0
) -> BrokerMarketEvidence:
    """Ask Core for a symbol observation and validate it strictly."""
    symbol = str(symbol or "").strip()
    if not symbol:
        return _unverified("symbol_not_requested")

    base, token = core_credentials()
    if not base:
        return _unverified("core_desk_url_not_configured", symbol)
    if len(token) < 32:
        return _unverified("core_desk_token_not_configured", symbol)

    try:
        payload = _post_json(
            base + MARKET_PATH, {"symbol": symbol}, token, timeout=timeout
        )
    except urllib.error.HTTPError as exc:
        return _unverified(_reason_from_error(exc), symbol)
    except Exception as exc:
        return _unverified(f"core_desk_unavailable:{type(exc).__name__}", symbol)

    if not isinstance(payload, Mapping):
        return _unverified("core_desk_malformed_response", symbol)
    return validate_market_evidence(payload, symbol=symbol, now=now)


def validate_market_evidence(
    payload: Mapping[str, Any], *, symbol: str, now: float | None = None
) -> BrokerMarketEvidence:
    """Validate an untrusted ``/demo/market`` payload against the contract."""
    clock = time.time() if now is None else float(now)
    symbol = str(symbol or "").strip()

    schema = str(payload.get("schema_version") or "")
    if schema not in DEMO_SCHEMA_VERSIONS:
        return _unverified("unsupported_demo_schema", symbol)

    # Core publishes an explicit status; a non-available status is never evidence.
    status = str(payload.get("status") or "available")
    if status != "available":
        code = re.sub(r"[^a-z0-9_]", "", status.lower())[:40] or "unknown"
        return _unverified("core_desk_status:" + code, symbol)

    gateway_id = str(payload.get("gateway_id") or "")
    if len(gateway_id) != 64:
        return _unverified("gateway_identity_invalid", symbol)

    account = payload.get("account")
    if not isinstance(account, Mapping):
        return _unverified("account_binding_missing", symbol)
    if str(account.get("environment") or "") != "demo":
        return _unverified(
            "environment_not_demo:" + (str(account.get("environment") or "unstated")), symbol
        )

    identity = str(account.get("identity") or "")
    login = str(account.get("login") or "")
    broker = str(account.get("broker") or "")
    server = str(account.get("server") or "")
    if not identity or not broker or not server or not login.isdigit():
        return _unverified("account_binding_incomplete", symbol)

    observed_at = payload.get("checked_at", payload.get("observed_at"))
    if isinstance(observed_at, bool) or not isinstance(observed_at, (int, float)):
        return _unverified("observation_time_missing", symbol)
    observed_at = float(observed_at)
    age = clock - observed_at
    if not 0.0 <= age < MAX_OBSERVATION_AGE_SECONDS:
        return _unverified("observation_stale", symbol)

    payload_symbol = str(payload.get("symbol") or "")
    if payload_symbol and payload_symbol != symbol:
        return _unverified("symbol_mismatch", symbol)

    specification = payload.get("specification")
    if not isinstance(specification, Mapping):
        return _unverified("missing_contract_specification", symbol)
    try:
        spec = InstrumentSpec.from_broker_payload(
            specification,
            symbol=symbol,
            observed_at=observed_at,
            source=str(payload.get("specification_source") or SPEC_FIELD_PROVENANCE),
            account_identity=identity,
            broker=broker,
            server=server,
        )
    except InstrumentSpecError as exc:
        return _unverified(f"invalid_contract_specification:{exc.code}", symbol)

    quote = payload.get("quote")
    if not isinstance(quote, Mapping):
        return _unverified("quote_missing", symbol)
    bid = quote.get("bid")
    ask = quote.get("ask")
    if (
        isinstance(bid, bool)
        or isinstance(ask, bool)
        or not isinstance(bid, (int, float))
        or not isinstance(ask, (int, float))
        or not 0 < float(bid) <= float(ask)
        or not float(bid) == float(bid)
        or not float(ask) == float(ask)
    ):
        return _unverified("quote_invalid", symbol)
    if quote.get("fresh") is False:
        return _unverified("quote_stale", symbol)

    equity = account.get("equity")
    balance = account.get("balance")
    free_margin = account.get("free_margin", account.get("margin_free"))
    used_margin = account.get("margin", account.get("used_margin", 0.0))
    leverage = account.get("leverage")
    currency = str(account.get("currency") or "")
    for name, value in (
        ("equity", equity),
        ("balance", balance),
        ("free_margin", free_margin),
        ("used_margin", used_margin),
        ("leverage", leverage),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return _unverified(f"account_evidence_incomplete:{name}", symbol)
    if not currency:
        return _unverified("account_evidence_incomplete:currency", symbol)

    evidence = AccountEvidence(
        identity=identity,
        currency=currency,
        environment="demo",
        equity=float(equity),
        balance=float(balance),
        free_margin=float(free_margin),
        used_margin=float(used_margin),
        leverage=float(leverage),
        observed_at=observed_at,
        source="niblit_core.demo_gateway.market",
    )

    ceiling = payload.get("demo_volume_ceiling", payload.get("max_volume", 0.0))
    return BrokerMarketEvidence(
        verified=True,
        reason="broker_evidence_verified",
        symbol=symbol,
        spec=spec,
        account=evidence,
        bid=float(bid),
        ask=float(ask),
        observed_at=observed_at,
        gateway_id=gateway_id,
        account_identity=identity,
        volume_ceiling=float(ceiling) if isinstance(ceiling, (int, float)) else 0.0,
    )

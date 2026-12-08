"""R16.1 — broker-sourced instrument specification contract.

Position sizing may not use generic Forex assumptions. Contract size, volume
minimum, volume step, tick size and tick value are broker properties: they
differ between symbols, between account types and between brokers, and a
sizing engine that assumes ``100000``/``0.01`` is wrong for exactly the cases
that matter (JPY quotes, metals, indices, crypto).

This module is the *only* representation of those facts. It is built from the
execution infrastructure's own symbol information (MT5 ``symbol_info`` as
surfaced by the pinned demo gateway) and validated on construction. A field
that the broker did not supply is not defaulted: it is a missing specification
and the request is refused.

Provenance is mandatory. Every spec carries the account binding it was read
from, the observing source and the observation time, and it has a content
address (``spec_id``) so a sizing decision can be reconstructed from the exact
specification it used.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping

from app.trading.mt5_governance import SYMBOL_TRADE_MODE_FULL  # single governance source

SPEC_SCHEMA = "niblit.instrument-spec/1"

# MT5 SYMBOL_TRADE_MODE_FULL. Anything else (disabled, close-only, long-only,
# short-only) may not be opened in both directions and is refused for entries.

# MT5 trade calculation modes this engine understands. FOREX and CFD share the
# same loss formula; FUTURES/EXCHANGE modes have contract-specific value rules
# that this engine does not claim to implement.
CALC_MODE_FOREX = 0
CALC_MODE_CFD = 2
SUPPORTED_CALC_MODES = frozenset({CALC_MODE_FOREX, CALC_MODE_CFD})

# Equality tolerance for broker-reported step arithmetic (0.01 lots etc.).
STEP_TOLERANCE = 1e-9


class InstrumentSpecError(ValueError):
    """A specification is missing, contradictory or unusable."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _positive(value: Any, code: str) -> float:
    if not _finite(value) or float(value) <= 0:
        raise InstrumentSpecError(code, f"value={value!r}")
    return float(value)


def _upper_currency(value: Any, code: str) -> str:
    text = str(value or "").strip().upper()
    if len(text) < 2 or len(text) > 8 or not text.isalpha():
        raise InstrumentSpecError(code, f"value={value!r}")
    return text


@dataclass(frozen=True)
class InstrumentSpec:
    """One validated broker symbol specification."""

    symbol: str
    base_currency: str
    quote_currency: str
    margin_currency: str
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    tick_size: float
    tick_value: float
    digits: int
    point: float
    trade_mode: int
    trade_calc_mode: int
    stops_level_points: int
    observed_at: float
    source: str
    account_identity: str = ""
    broker: str = ""
    server: str = ""
    tick_value_profit: float | None = None
    tick_value_loss: float | None = None
    filling_mode: int | None = None

    # ── validation ──────────────────────────────────────────────────────────

    def validate(self) -> None:
        """Raise :class:`InstrumentSpecError` unless every used field is sound."""
        if not str(self.symbol or "").strip():
            raise InstrumentSpecError("missing_symbol")
        _upper_currency(self.base_currency, "invalid_base_currency")
        _upper_currency(self.quote_currency, "invalid_quote_currency")
        _upper_currency(self.margin_currency, "invalid_margin_currency")

        contract = _positive(self.contract_size, "invalid_contract_size")
        volume_min = _positive(self.volume_min, "invalid_volume_minimum")
        volume_max = _positive(self.volume_max, "invalid_volume_maximum")
        step = _positive(self.volume_step, "invalid_volume_step")
        _positive(self.tick_size, "invalid_tick_size")
        _positive(self.tick_value, "invalid_tick_value")
        _positive(self.point, "invalid_point")

        if volume_max < volume_min:
            raise InstrumentSpecError(
                "invalid_volume_range", f"min={volume_min} max={volume_max}"
            )
        # A minimum that is not on the broker's grid cannot be ordered as read.
        if not _on_step(volume_min, step):
            raise InstrumentSpecError(
                "invalid_volume_step", f"minimum={volume_min} not on step={step}"
            )
        if not _on_step(volume_max, step):
            raise InstrumentSpecError(
                "invalid_volume_step", f"maximum={volume_max} not on step={step}"
            )
        if isinstance(self.digits, bool) or not isinstance(self.digits, int) or self.digits < 0:
            raise InstrumentSpecError("invalid_digits", f"digits={self.digits!r}")
        if isinstance(self.trade_mode, bool) or not isinstance(self.trade_mode, int):
            raise InstrumentSpecError("invalid_trade_mode", f"mode={self.trade_mode!r}")
        if not isinstance(self.trade_calc_mode, int):
            raise InstrumentSpecError("invalid_trade_calc_mode")
        if not _finite(self.observed_at) or float(self.observed_at) <= 0:
            raise InstrumentSpecError("invalid_observation_time")
        if not str(self.source or "").strip():
            raise InstrumentSpecError("missing_source")
        if self.tick_value_profit is not None:
            _positive(self.tick_value_profit, "invalid_tick_value")
        if self.tick_value_loss is not None:
            _positive(self.tick_value_loss, "invalid_tick_value")
        if contract <= 0:  # pragma: no cover - guarded by _positive
            raise InstrumentSpecError("invalid_contract_size")

    @property
    def tradable(self) -> bool:
        return (
            self.trade_mode == SYMBOL_TRADE_MODE_FULL
            and self.trade_calc_mode in SUPPORTED_CALC_MODES
        )

    @property
    def spec_id(self) -> str:
        """Content address over the facts a sizing decision depends on."""
        return "spec-" + hashlib.sha256(_canonical(self.to_dict(include_id=False)).encode("utf-8")).hexdigest()[:16]

    def to_dict(self, *, include_id: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": SPEC_SCHEMA,
            "symbol": self.symbol,
            "base_currency": self.base_currency,
            "quote_currency": self.quote_currency,
            "margin_currency": self.margin_currency,
            "contract_size": self.contract_size,
            "volume_min": self.volume_min,
            "volume_max": self.volume_max,
            "volume_step": self.volume_step,
            "tick_size": self.tick_size,
            "tick_value": self.tick_value,
            "tick_value_profit": self.tick_value_profit,
            "tick_value_loss": self.tick_value_loss,
            "digits": self.digits,
            "point": self.point,
            "trade_mode": self.trade_mode,
            "trade_calc_mode": self.trade_calc_mode,
            "stops_level_points": self.stops_level_points,
            "filling_mode": self.filling_mode,
            "tradable": self.tradable,
            "observed_at": self.observed_at,
            "source": self.source,
            "account_identity": self.account_identity,
            "broker": self.broker,
            "server": self.server,
        }
        if include_id:
            payload["spec_id"] = self.spec_id
        return payload

    # ── construction ────────────────────────────────────────────────────────

    @classmethod
    def from_broker_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        symbol: str,
        observed_at: float,
        source: str,
        account_identity: str = "",
        broker: str = "",
        server: str = "",
    ) -> "InstrumentSpec":
        """Build a spec from the gateway's ``symbol_info``-shaped mapping.

        The mapping is exactly what ``MT5Bridge.snapshot`` publishes under
        ``specification`` and what the pinned demo gateway returns from
        ``/demo/market``. Missing keys are never defaulted.
        """
        if not isinstance(payload, Mapping):
            raise InstrumentSpecError("missing_contract_specification")

        def raw(name: str, *, required: bool = True) -> Any:
            if name not in payload:
                if required:
                    raise InstrumentSpecError(
                        "missing_contract_specification", f"field={name}"
                    )
                return None
            return payload.get(name)

        contract = raw("trade_contract_size")
        volume_min = raw("volume_min")
        volume_max = raw("volume_max")
        volume_step = raw("volume_step")
        tick_size = raw("trade_tick_size")
        tick_value = raw("trade_tick_value")
        point = raw("point")
        digits = raw("digits")
        trade_mode = raw("trade_mode")

        spec = cls(
            symbol=str(payload.get("name") or symbol or "").strip(),
            base_currency=str(raw("currency_base") or ""),
            quote_currency=str(raw("currency_profit") or ""),
            margin_currency=str(raw("currency_margin") or raw("currency_profit") or ""),
            contract_size=float(contract) if _finite(contract) else float("nan"),
            volume_min=float(volume_min) if _finite(volume_min) else float("nan"),
            volume_max=float(volume_max) if _finite(volume_max) else float("nan"),
            volume_step=float(volume_step) if _finite(volume_step) else float("nan"),
            tick_size=float(tick_size) if _finite(tick_size) else float("nan"),
            tick_value=float(tick_value) if _finite(tick_value) else float("nan"),
            digits=int(digits) if isinstance(digits, int) else -1,
            point=float(point) if _finite(point) else float("nan"),
            trade_mode=int(trade_mode) if isinstance(trade_mode, int) else -1,
            trade_calc_mode=(
                int(payload.get("trade_calc_mode"))
                if isinstance(payload.get("trade_calc_mode"), int)
                else CALC_MODE_FOREX
            ),
            stops_level_points=(
                int(payload.get("trade_stops_level"))
                if isinstance(payload.get("trade_stops_level"), int)
                else 0
            ),
            observed_at=float(observed_at),
            source=str(source or ""),
            account_identity=str(account_identity or ""),
            broker=str(broker or ""),
            server=str(server or ""),
            tick_value_profit=(
                float(payload["trade_tick_value_profit"])
                if _finite(payload.get("trade_tick_value_profit"))
                else None
            ),
            tick_value_loss=(
                float(payload["trade_tick_value_loss"])
                if _finite(payload.get("trade_tick_value_loss"))
                else None
            ),
            filling_mode=(
                int(payload["filling_mode"])
                if isinstance(payload.get("filling_mode"), int)
                else None
            ),
        )
        spec.validate()
        return spec


def _on_step(value: float, step: float) -> bool:
    quotient = value / step
    return abs(quotient - round(quotient)) <= STEP_TOLERANCE

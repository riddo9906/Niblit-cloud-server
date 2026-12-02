"""Instrument facts the local simulator is allowed to use.

These are *recorded* broker facts from the R16.1 read-only MetaTrader 5 capture
(Exness demo 486129611, server Exness-MT5Trial10, observed_at 1795702397.74),
not values invented for a test. The simulator refuses any symbol that is not in
this table: a simulated fill must use the real contract size, volume grid and
tick size, otherwise the accounting it produces would be fiction.

Refresh procedure: re-run the read-only capture and update one entry, keeping
``source`` and ``observed_at`` truthful.
"""

from __future__ import annotations

from ..trading.instrument_spec import InstrumentSpec

# For a symbol quoted in another currency, the broker's ``trade_tick_value`` is
# ``contract_size * tick_size / quote_price`` in account currency. Recording the
# formula is what lets two readings be reconciled instead of one being chosen.
TICK_VALUE_FORMULA = "contract_size * tick_size / quote_price"

EVIDENCE_OBSERVED_AT = 1_795_702_397.7403135
EVIDENCE_SOURCE = "r16.1:metatrader5 demo capture (read-only)"
ACCOUNT_IDENTITY = "486129611"

_FACTS: dict[str, dict[str, object]] = {
    "EURUSDm": {
        "base": "EUR",
        "quote": "USD",
        "margin": "EUR",
        "contract": 100_000.0,
        "volume_max": 200.0,
        "tick_size": 0.00001,
        "tick_value": 1.0,
        "digits": 5,
        "point": 0.00001,
    },
    "USDJPYm": {
        "base": "USD",
        "quote": "JPY",
        "margin": "USD",
        "contract": 100_000.0,
        "volume_max": 300.0,
        "tick_size": 0.001,
        "tick_value": 0.6281446491498062,
        "digits": 3,
        "point": 0.001,
    },
}


def implied_quote_price(tick_value: float, *, contract_size: float, tick_size: float) -> float:
    """Invert the tick-value formula: the quote price a reading corresponds to."""
    if tick_value <= 0 or contract_size <= 0 or tick_size <= 0:
        raise ValueError("tick value, contract size and tick size must be positive")
    return contract_size * tick_size / float(tick_value)


def tick_value_evidence(tick_value: float, *, contract_size: float, tick_size: float) -> dict:
    """Describe one tick-value reading in terms of its implied price basis."""
    return {
        "tick_value": float(tick_value),
        "contract_size": float(contract_size),
        "tick_size": float(tick_size),
        "formula": TICK_VALUE_FORMULA,
        "implied_quote_price": implied_quote_price(
            tick_value, contract_size=contract_size, tick_size=tick_size
        ),
        "source": EVIDENCE_SOURCE,
        "observed_at": EVIDENCE_OBSERVED_AT,
    }


def simulate_spec(symbol: str) -> InstrumentSpec:
    facts = _FACTS.get(symbol)
    if facts is None:
        raise KeyError(symbol)
    return InstrumentSpec(
        symbol=symbol,
        base_currency=str(facts["base"]),
        quote_currency=str(facts["quote"]),
        margin_currency=str(facts["margin"]),
        contract_size=float(facts["contract"]),
        volume_min=0.01,
        volume_max=float(facts["volume_max"]),
        volume_step=0.01,
        tick_size=float(facts["tick_size"]),
        tick_value=float(facts["tick_value"]),
        digits=int(facts["digits"]),
        point=float(facts["point"]),
        trade_mode=4,
        trade_calc_mode=0,
        stops_level_points=0,
        observed_at=EVIDENCE_OBSERVED_AT,
        source=EVIDENCE_SOURCE,
        account_identity=ACCOUNT_IDENTITY,
        broker="Exness Technologies Ltd",
        server="Exness-MT5Trial10",
    )


def known_symbols() -> tuple[str, ...]:
    return tuple(sorted(_FACTS))


def instrument_table() -> list[dict[str, object]]:
    return [simulate_spec(symbol).to_dict() for symbol in known_symbols()]

"""R16.1 — broker evidence contract tests.

These tests exercise the *validation* of an untrusted ``/demo/market`` payload.
They are contract-tested, not integration-tested: no Core desk is configured and
no broker is contacted. The payloads use the real Exness-MT5Trial10 symbol
specifications captured on 2026-11-26.
"""

from __future__ import annotations

import pytest

from app.trading.broker_evidence import (
    BrokerMarketEvidence,
    fetch_market_evidence,
    validate_market_evidence,
)

NOW = 1_795_701_200.0

EURUSD_SPEC = {
    "name": "EURUSDm",
    "currency_base": "EUR",
    "currency_profit": "USD",
    "currency_margin": "EUR",
    "trade_contract_size": 100000.0,
    "volume_min": 0.01,
    "volume_max": 200.0,
    "volume_step": 0.01,
    "trade_tick_size": 1e-05,
    "trade_tick_value": 1.0,
    "trade_tick_value_profit": 1.0,
    "trade_tick_value_loss": 1.0,
    "point": 1e-05,
    "digits": 5,
    "trade_stops_level": 0,
    "trade_freeze_level": 0,
    "trade_mode": 4,
    "trade_calc_mode": 0,
    "filling_mode": 3,
}

ACCOUNT = {
    "broker": "Exness Technologies Ltd",
    "server": "Exness-MT5Trial10",
    "login": "486129611",
    "environment": "demo",
    "identity": "0123456789abcdef",
    "terminal_id": "0123456789abcdef0123",
    "terminal_path": "C:\\Program Files\\MetaTrader 5\\terminal64.exe",
    "currency": "USD",
    "balance": 10003.54,
    "equity": 10003.54,
    "margin": 0.0,
    "free_margin": 10003.54,
    "leverage": 2,
}


def payload(**overrides):
    base = {
        "schema_version": "exness-demo/1",
        "gateway_id": "a" * 64,
        "account": dict(ACCOUNT),
        "symbol": "EURUSDm",
        "checked_at": NOW - 1.0,
        "specification": dict(EURUSD_SPEC),
        "quote": {"bid": 1.09818, "ask": 1.09826, "fresh": True},
        "demo_volume_ceiling": 0.01,
    }
    base.update(overrides)
    return base


class TestVerifiedEvidence:
    def test_real_shaped_payload_is_accepted(self):
        evidence = validate_market_evidence(payload(), symbol="EURUSDm", now=NOW)
        assert evidence.verified is True
        assert evidence.reason == "broker_evidence_verified"
        assert evidence.spec is not None
        assert evidence.spec.contract_size == 100000.0
        assert evidence.spec.volume_step == 0.01
        assert evidence.spec.quote_currency == "USD"
        assert evidence.account is not None
        assert evidence.account.currency == "USD"
        assert evidence.account.leverage == 2.0
        assert evidence.account.equity == pytest.approx(10003.54)
        assert evidence.bid == pytest.approx(1.09818)
        assert evidence.ask == pytest.approx(1.09826)
        assert evidence.volume_ceiling == 0.01

    def test_executable_entry_is_side_aware(self):
        evidence = validate_market_evidence(payload(), symbol="EURUSDm", now=NOW)
        assert evidence.entry_for("long") == pytest.approx(1.09826)
        assert evidence.entry_for("short") == pytest.approx(1.09818)

    def test_public_view_carries_no_credentials(self):
        record = validate_market_evidence(payload(), symbol="EURUSDm", now=NOW).to_dict()
        text = str(record)
        assert "token" not in text.lower()
        assert "password" not in text.lower()
        assert "secret" not in text.lower()

    def test_account_evidence_id_is_derived_from_the_observation(self):
        first = validate_market_evidence(payload(), symbol="EURUSDm", now=NOW)
        changed = validate_market_evidence(
            payload(account={**ACCOUNT, "equity": 9999.0}), symbol="EURUSDm", now=NOW
        )
        assert first.account is not None and changed.account is not None
        assert first.account.evidence_id != changed.account.evidence_id


class TestRefusals:
    def test_live_environment_is_refused(self):
        evidence = validate_market_evidence(
            payload(account={**ACCOUNT, "environment": "live"}),
            symbol="EURUSDm",
            now=NOW,
        )
        assert evidence.verified is False
        assert evidence.reason == "environment_not_demo:live"

    def test_unstated_environment_is_refused(self):
        account = {k: v for k, v in ACCOUNT.items() if k != "environment"}
        evidence = validate_market_evidence(payload(account=account), symbol="EURUSDm", now=NOW)
        assert evidence.reason == "environment_not_demo:unstated"

    def test_unsupported_schema_is_refused(self):
        evidence = validate_market_evidence(
            payload(schema_version="exness-demo/2"), symbol="EURUSDm", now=NOW
        )
        assert evidence.reason == "unsupported_demo_schema"

    def test_wrong_gateway_identity_is_refused(self):
        evidence = validate_market_evidence(payload(gateway_id="abc"), symbol="EURUSDm", now=NOW)
        assert evidence.reason == "gateway_identity_invalid"

    def test_stale_observation_is_refused(self):
        evidence = validate_market_evidence(
            payload(checked_at=NOW - 60.0), symbol="EURUSDm", now=NOW
        )
        assert evidence.reason == "observation_stale"

    def test_future_observation_is_refused(self):
        evidence = validate_market_evidence(
            payload(checked_at=NOW + 60.0), symbol="EURUSDm", now=NOW
        )
        assert evidence.reason == "observation_stale"

    def test_missing_observation_time_is_refused(self):
        data = payload()
        data.pop("checked_at")
        assert validate_market_evidence(data, symbol="EURUSDm", now=NOW).reason == (
            "observation_time_missing"
        )

    def test_missing_specification_is_refused(self):
        evidence = validate_market_evidence(
            payload(specification=None), symbol="EURUSDm", now=NOW
        )
        assert evidence.reason == "missing_contract_specification"

    def test_invalid_specification_is_refused(self):
        evidence = validate_market_evidence(
            payload(specification={**EURUSD_SPEC, "trade_contract_size": 0.0}),
            symbol="EURUSDm",
            now=NOW,
        )
        assert evidence.reason.startswith("invalid_contract_specification:")

    def test_contradictory_symbol_is_refused(self):
        evidence = validate_market_evidence(payload(), symbol="GBPUSDm", now=NOW)
        assert evidence.reason == "symbol_mismatch"

    def test_invalid_quotes_are_refused(self):
        for quote in (
            {"bid": 0.0, "ask": 1.1},
            {"bid": 1.2, "ask": 1.1},
            {"bid": "1.0", "ask": 1.1},
            {},
        ):
            evidence = validate_market_evidence(
                payload(quote=quote), symbol="EURUSDm", now=NOW
            )
            assert evidence.verified is False
            assert evidence.reason in ("quote_invalid", "quote_missing")

    def test_stale_quote_is_refused(self):
        evidence = validate_market_evidence(
            payload(quote={"bid": 1.09818, "ask": 1.09826, "fresh": False}),
            symbol="EURUSDm",
            now=NOW,
        )
        assert evidence.reason == "quote_stale"

    def test_incomplete_account_evidence_is_refused(self):
        for field in ("equity", "balance", "free_margin", "leverage", "currency"):
            account = {k: v for k, v in ACCOUNT.items() if k != field}
            evidence = validate_market_evidence(
                payload(account=account), symbol="EURUSDm", now=NOW
            )
            assert evidence.reason == f"account_evidence_incomplete:{field}"

    def test_incomplete_account_binding_is_refused(self):
        for field in ("identity", "broker", "server", "login"):
            account = {k: v for k, v in ACCOUNT.items() if k != field}
            evidence = validate_market_evidence(
                payload(account=account), symbol="EURUSDm", now=NOW
            )
            assert evidence.reason == "account_binding_incomplete"

    def test_a_refusal_carries_no_spec_or_account(self):
        evidence = validate_market_evidence(payload(specification=None), symbol="EURUSDm", now=NOW)
        assert evidence.spec is None
        assert evidence.account is None
        assert evidence.to_dict()["verified"] is False


class TestConfigurationFailsClosed:
    def test_unconfigured_core_returns_a_reason_not_a_default(self, monkeypatch):
        monkeypatch.delenv("NIBLIT_CORE_DESK_URL", raising=False)
        evidence = fetch_market_evidence("EURUSDm")
        assert isinstance(evidence, BrokerMarketEvidence)
        assert evidence.verified is False
        assert evidence.reason == "core_desk_url_not_configured"

    def test_short_token_is_refused(self, monkeypatch):
        monkeypatch.setenv("NIBLIT_CORE_DESK_URL", "http://127.0.0.1:5000")
        monkeypatch.setenv("NIBLIT_CORE_DESK_TOKEN", "short")
        evidence = fetch_market_evidence("EURUSDm")
        assert evidence.reason == "core_desk_token_not_configured"

    def test_unreachable_core_is_reported(self, monkeypatch):
        import urllib.error

        from app.trading import broker_evidence

        monkeypatch.setenv("NIBLIT_CORE_DESK_URL", "http://127.0.0.1:9")
        monkeypatch.setenv("NIBLIT_CORE_DESK_TOKEN", "t" * 40)

        def unreachable(*_args, **_kwargs):
            raise urllib.error.URLError("unreachable")

        monkeypatch.setattr(broker_evidence, "_post_json", unreachable)
        evidence = fetch_market_evidence("EURUSDm", timeout=1.0)
        assert evidence.verified is False
        assert evidence.reason == "core_desk_unavailable:URLError"

    def test_core_reason_survives_an_http_error(self, monkeypatch):
        """Core's stale/invalid/unavailable distinction must reach the caller."""
        import io
        import json
        import urllib.error

        from app.trading import broker_evidence

        monkeypatch.setenv("NIBLIT_CORE_DESK_URL", "http://127.0.0.1:5000")
        monkeypatch.setenv("NIBLIT_CORE_DESK_TOKEN", "t" * 40)

        def refuse(url, payload, token, *, timeout):
            body = json.dumps(
                {"detail": {"status": "stale", "reason": "observation_stale", "detail": "16.4s"}}
            ).encode("utf-8")
            raise urllib.error.HTTPError(url, 409, "Conflict", {}, io.BytesIO(body))

        monkeypatch.setattr(broker_evidence, "_post_json", refuse)
        evidence = broker_evidence.fetch_market_evidence("EURUSDm")
        assert evidence.verified is False
        assert evidence.reason == "core_desk_rejected:observation_stale"

    def test_non_json_error_body_keeps_the_http_status(self, monkeypatch):
        import io
        import urllib.error

        from app.trading import broker_evidence

        monkeypatch.setenv("NIBLIT_CORE_DESK_URL", "http://127.0.0.1:5000")
        monkeypatch.setenv("NIBLIT_CORE_DESK_TOKEN", "t" * 40)

        def refuse(url, payload, token, *, timeout):
            raise urllib.error.HTTPError(url, 503, "Unavailable", {}, io.BytesIO(b"<html>"))

        monkeypatch.setattr(broker_evidence, "_post_json", refuse)
        assert broker_evidence.fetch_market_evidence("EURUSDm").reason == "core_desk_http_503"

    def test_non_available_status_is_not_evidence(self):
        evidence = validate_market_evidence(
            payload(status="unavailable"), symbol="EURUSDm", now=NOW
        )
        assert evidence.verified is False
        assert evidence.reason == "core_desk_status:unavailable"

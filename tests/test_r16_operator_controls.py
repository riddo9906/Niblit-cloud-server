"""R16 Phase C — operator controls must be authoritative and default-deny.

Every enablement in these tests goes through the real control object with a
verification object that mimics what Core returns. A local "enabled" flag is
never sufficient, and a denial always carries a reason code.
"""

from __future__ import annotations

import time

import pytest

from app.trading.models import PortfolioState, TradeIntent
from app.trading.operator import (
    OperatorControl,
    REASON_ALLOWED,
    REASON_AUTHORITY_NOT_DERIVED,
    REASON_DISABLED,
    REASON_EXPOSURE_LIMIT,
    REASON_HALTED,
    REASON_OUTSIDE_SESSION,
    REASON_POSITION_LIMIT,
    REASON_SYMBOL_NOT_ALLOWED,
    REASON_VERIFICATION_STALE,
    REASON_VOLUME_EXCEEDED,
    REASON_VOLUME_INVALID,
)
from app.trading.demo_verification import AccountVerification
from app.trading.mt5_governance import HARD_MAX_POSITIONS, HARD_MAX_VOLUME

NOW = 1_800_000_000.0
# 12:00 UTC — inside the default test session.
NOON_UTC = 1_800_000_000.0 - (1_800_000_000.0 % 86400.0) + 12 * 3600


def _verification(**overrides) -> AccountVerification:
    base = dict(
        verified=True,
        reason="demo_account_verified",
        environment="demo",
        broker="Exness",
        server="Exness-Demo",
        login="12345678",
        identity="exness:demo:12345678",
        gateway_id="a" * 64,
        funded_execution_enabled=False,
        observed_at=NOW,
        verified_at=NOW,
        source="test",
    )
    base.update(overrides)
    return AccountVerification(**base)


def _intent(**overrides) -> TradeIntent:
    base = dict(
        symbol="EURUSD",
        side="long",
        quantity=0.01,
        entry_price=1.0850,
        stop_loss=1.0820,
        take_profit=1.0930,
        confidence=0.8,
        approved=True,
        execution_authorized=True,
        authority_stages=(
            ("reasoning", "approved"),
            ("proposal", "valid"),
            ("governance", "not_applicable"),
            ("risk", "approved"),
            ("authorization", "approved"),
        ),
        authority_reason="reasoning_and_risk_approved",
    )
    base.update(overrides)
    return TradeIntent(**base)


def _portfolio(**overrides) -> PortfolioState:
    base = dict(total_equity=10000.0, available_capital=8000.0, open_positions=0, current_exposure=0.0)
    base.update(overrides)
    return PortfolioState(**base)


def _enable(control: OperatorControl, **overrides):
    kwargs = dict(
        verification=_verification(verified_at=NOON_UTC, observed_at=NOON_UTC),
        allowlist=["EURUSD"],
        max_volume=min(0.02, HARD_MAX_VOLUME),
        max_positions=HARD_MAX_POSITIONS,
        max_exposure=0.30,
        session_start_utc=0.0,
        session_end_utc=24.0,
        actor="operator-1",
        now=NOON_UTC,
    )
    kwargs.update(overrides)
    return control.enable(**kwargs)


# ── default deny ────────────────────────────────────────────────────────────


def test_new_control_is_disabled_and_live_is_inaccessible():
    control = OperatorControl()
    status = control.status()

    assert status["enabled"] is False
    assert status["halted"] is False
    assert status["live_trading"] is False
    assert status["limits"]["allowlist"] == []


def test_submission_is_denied_by_default():
    control = OperatorControl()
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_DISABLED


def test_an_authorised_intent_alone_cannot_execute():
    """A perfect intent is still refused until an operator enables execution."""
    decision = OperatorControl().authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=NOON_UTC
    )
    assert decision.allowed is False


# ── enablement requires a verified demo account ─────────────────────────────


def test_enable_succeeds_with_a_fresh_demo_verification():
    control = OperatorControl()
    result = _enable(control)

    assert result["enabled"] is True
    assert result["reason"] == "demo_execution_enabled"
    assert control.status()["enabled"] is True


def test_enable_is_refused_without_verification():
    result = _enable(OperatorControl(), verification=None)

    assert result["enabled"] is False
    assert result["reason"] == "demo_account_not_verified"


def test_enable_is_refused_for_a_live_account():
    result = _enable(
        OperatorControl(), verification=_verification(environment="live")
    )

    assert result["enabled"] is False
    assert result["reason"] == "environment_not_demo"


def test_enable_is_refused_when_funded_execution_is_not_disabled():
    result = _enable(
        OperatorControl(), verification=_verification(funded_execution_enabled=True)
    )

    assert result["enabled"] is False
    assert result["reason"] == "funded_execution_not_disabled"


def test_enable_is_refused_for_a_stale_verification():
    stale = _verification(verified_at=NOON_UTC - 600, observed_at=NOON_UTC - 600)
    result = _enable(OperatorControl(), verification=stale)

    assert result["enabled"] is False
    assert result["reason"] == REASON_VERIFICATION_STALE


def test_enable_requires_an_actor():
    result = _enable(OperatorControl(), actor="")
    assert result["enabled"] is False
    assert result["reason"] == "operator_actor_required"


def test_enable_requires_an_instrument_allowlist():
    result = _enable(OperatorControl(), allowlist=["", "  "])
    assert result["enabled"] is False
    assert result["reason"] == "instrument_allowlist_empty"


# ── limits cannot exceed the hard caps ─────────────────────────────────────


@pytest.mark.parametrize("volume", [0.0, -0.01, 5.0, "0.01", None])
def test_enable_rejects_an_invalid_volume(volume):
    result = _enable(OperatorControl(), max_volume=volume)
    assert result["enabled"] is False
    assert result["reason"] == REASON_VOLUME_INVALID


def test_enable_rejects_volume_above_the_hard_cap():
    result = _enable(OperatorControl(), max_volume=round(HARD_MAX_VOLUME + 0.01, 4))
    assert result["enabled"] is False
    assert result["reason"] == REASON_VOLUME_INVALID


@pytest.mark.parametrize("positions", [0, 99, True, 1.5])
def test_enable_rejects_an_invalid_position_limit(positions):
    result = _enable(OperatorControl(), max_positions=positions)
    assert result["enabled"] is False
    assert result["reason"] == REASON_POSITION_LIMIT


@pytest.mark.parametrize("exposure", [0.0, 2.0, None])
def test_enable_rejects_an_invalid_exposure_limit(exposure):
    result = _enable(OperatorControl(), max_exposure=exposure)
    assert result["enabled"] is False
    assert result["reason"] == REASON_EXPOSURE_LIMIT


@pytest.mark.parametrize("window", [(12.0, 8.0), (-1.0, 5.0), (0.0, 25.0)])
def test_enable_rejects_an_invalid_session_window(window):
    result = _enable(
        OperatorControl(), session_start_utc=window[0], session_end_utc=window[1]
    )
    assert result["enabled"] is False
    assert result["reason"] == REASON_OUTSIDE_SESSION


# ── the submission gate ────────────────────────────────────────────────────


def test_enabled_control_allows_a_conforming_order():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is True
    assert decision.reason == REASON_ALLOWED
    assert decision.exposure_after == pytest.approx(0.01 * 1.0850 / 10000.0)


def test_symbol_outside_the_allowlist_is_refused():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(symbol="GBPUSD"), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_SYMBOL_NOT_ALLOWED


def test_volume_above_the_permitted_amount_is_refused():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(quantity=0.5), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_VOLUME_EXCEEDED


def test_non_positive_volume_is_refused():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(quantity=0.0), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_VOLUME_INVALID


def test_position_limit_is_respected():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(open_positions=HARD_MAX_POSITIONS),
        now=NOON_UTC,
    )

    assert decision.allowed is False
    assert decision.reason == REASON_POSITION_LIMIT


def test_aggregate_exposure_is_respected():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(current_exposure=0.30), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_EXPOSURE_LIMIT


def test_orders_outside_the_session_are_refused():
    control = OperatorControl()
    _enable(control, session_start_utc=8.0, session_end_utc=10.0)
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_OUTSIDE_SESSION


def test_operator_gate_re_derives_authority_instead_of_trusting_the_boolean():
    control = OperatorControl()
    _enable(control)
    forged = _intent(
        authority_stages=(
            ("reasoning", "approved"),
            ("proposal", "valid"),
            ("governance", "not_applicable"),
            ("risk", "rejected"),
            ("authorization", "approved"),
        )
    )
    decision = control.authorize_submission(
        intent=forged, portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_AUTHORITY_NOT_DERIVED
    assert "risk_not_approved" in decision.detail


def test_missing_authority_stages_are_refused():
    control = OperatorControl()
    _enable(control)
    decision = control.authorize_submission(
        intent=_intent(authority_stages=()), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_AUTHORITY_NOT_DERIVED


def test_stale_verification_blocks_submissions_without_disabling_silently():
    control = OperatorControl()
    _enable(control)
    later = NOON_UTC + 3600
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=later
    )

    assert decision.allowed is False
    assert decision.reason == REASON_VERIFICATION_STALE
    assert control.status()["enabled"] is True


# ── stop and disable ───────────────────────────────────────────────────────


def test_stop_immediately_blocks_new_submissions():
    control = OperatorControl()
    _enable(control)
    control.stop(actor="operator-1", now=NOON_UTC)
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_HALTED
    assert control.status()["halted"] is True
    assert control.status()["enabled"] is False


def test_stop_is_idempotent_and_revisable_only_by_a_new_enable():
    control = OperatorControl()
    _enable(control)
    first = control.stop(actor="operator-1", now=NOON_UTC)
    second = control.stop(actor="operator-1", now=NOON_UTC)

    assert first["halted"] is True
    assert second["halted"] is True
    assert second["revision"] >= first["revision"]

    _enable(control, now=NOON_UTC + 10)
    assert control.status()["halted"] is False


def test_disable_blocks_submissions():
    control = OperatorControl()
    _enable(control)
    control.disable(actor="operator-1", now=NOON_UTC)
    decision = control.authorize_submission(
        intent=_intent(), portfolio=_portfolio(), now=NOON_UTC
    )

    assert decision.allowed is False
    assert decision.reason == REASON_DISABLED


# ── denial audit ───────────────────────────────────────────────────────────


def test_denials_are_recorded_with_reason_codes():
    control = OperatorControl()
    _enable(control)
    control.authorize_submission(
        intent=_intent(symbol="XAUUSD"), portfolio=_portfolio(), now=NOON_UTC
    )
    denials = control.denials()

    assert denials
    assert denials[-1]["reason"] == REASON_SYMBOL_NOT_ALLOWED
    assert control.status()["recent_denials"][-1]["reason"] == REASON_SYMBOL_NOT_ALLOWED


def test_enable_response_reports_revision_for_audit():
    control = OperatorControl()
    first = _enable(control)
    second = _enable(control, now=NOON_UTC)

    assert second["revision"] > first["revision"]

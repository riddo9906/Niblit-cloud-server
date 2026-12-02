"""Invariants for the fail-closed model gate (audit criteria A1 and A2)."""

from __future__ import annotations

import pathlib

TRADING_SOURCE = pathlib.Path(__file__).resolve().parents[1] / "app" / "trading"


def test_no_trading_component_returns_an_approval_constant():
    offenders = [
        path.name
        for path in TRADING_SOURCE.glob("*.py")
        if "approved=True" in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_pipeline_does_not_fabricate_a_default_validation():
    source = (TRADING_SOURCE / "pipeline.py").read_text(encoding="utf-8")
    assert "validation or GGUFValidation(" not in source
    assert "risk or RiskAssessment(allowed=True)" not in source


def test_pipeline_gates_intent_on_an_authoritative_verdict():
    source = (TRADING_SOURCE / "pipeline.py").read_text(encoding="utf-8")
    assert 'validation.status != "ok"' in source
    assert "model_validation_" in source

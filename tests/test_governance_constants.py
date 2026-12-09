"""Single-source governance constants for the trading app.

Governance values are declared exactly once, in ``app.trading.mt5_governance``.
Every readiness and execution surface imports them from there, so no surface can
report a stale governance value while another reports the current one.

These tests fail if a governance literal or a governance constant declaration is
written into a module under ``app`` again.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from app.trading import (
    adaptive_gguf_engine,
    approval_gate_manifest,
    broker_evidence,
    cloud_structural_diagnostics,
    demo_verification,
    developer_mode_config,
    fx_sizing,
    governed_workflows,
    instrument_spec,
    live_trading_test_harness,
    market_desk_strategy_session,
    master_release_readiness,
    mode_state,
    mt5_account_view,
    mt5_dispatch,
    mt5_governance,
    mt5_live_projection,
    mt5_live_session_runner,
    mt5_official_order_control,
    operator,
    pattern_cognition,
    pretrade_risk,
    session_3h_adaptive_controller,
    session_gate_readiness,
    session_preflight_orchestrator,
    sim_api,
    skill_tree_engine,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = REPO_ROOT / "app"
CANONICAL_MODULE = APP_ROOT / "trading" / "mt5_governance.py"

#: The governance values are pinned here on purpose: this is the only place in
#: the test suite that spells them out for the duplication scan to compare to.
EXPECTED_TICKET = 622748453
EXPECTED_POSITION_ID = "622748453"
EXPECTED_STEPS = 16
EXPECTED_MAX_VOLUME = mt5_governance.HARD_MAX_VOLUME
EXPECTED_MAX_POSITIONS = mt5_governance.HARD_MAX_POSITIONS
EXPECTED_RESTART_PORTS = {
    "niblit-core": 8801,
    "niblit-mcp-gateway": 8794,
}
EXPECTED_RESTART_PIDS = {
    "niblit-core": 18468,
    "niblit-mcp-gateway": 4404,
}

#: Literals that may appear only in the governance module.
PINNED_LITERALS = frozenset(
    {
        EXPECTED_TICKET,
        EXPECTED_POSITION_ID,
        "8801",
        8801,
        "8794",
        8794,
        "8795",
        8795,
        "8791",
        8791,
        11435,
        18468,
        4404,
    }
)

#: Constant names that may not be bound to a literal outside the canonical module.
GOVERNANCE_NAMES = frozenset(
    {
        "DEFAULT_TRADING_BACKEND",
        "MAX_STEPS_PER_CALL",
        "PROTECTED_POSITION_ID",
        "RESERVED_BROKER_POSITION",
        "HARD_MAX_VOLUME",
        "HARD_MAX_POSITIONS",
        "DEFAULT_MAX_VOLUME",
        "SYMBOL_TRADE_MODE_FULL",
        "LONG_SIDES",
        "SHORT_SIDES",
        "CORE_DESK_URL_ENV",
        "CORE_DESK_TOKEN_ENV",
        "DEMO_SCHEMA_VERSIONS",
        "UI_EXE_ENV",
        "EXPECTED_RESTART_SERVICES",
        "EXPECTED_RESTART_PLAN",
        "RESTART_HEALTH_CHECKS",
        "REQUIRED_LOCAL_HEALTH_PORTS",
        "DEFAULT_EDGE_PORTS",
    }
)

#: Service ports that may only be spelled inside a governance-derived endpoint.
PINNED_PORTS = frozenset({8801, 8794, 8795, 8791, 11435})

#: Payload keys that report the default backend. Their value must be the
#: governance constant, never the "paper" literal.
BACKEND_LABEL_KEYS = frozenset(
    {
        "backend_default",
        "trading_backend_default",
        "default_backend_mode",
        "backend_mode",
        "trading_backend",
        "NIBLIT_TRADING_BACKEND",
    }
)

#: Parameters whose default must come from the governance module, not a literal.
GOVERNANCE_DEFAULT_PARAMETERS = frozenset({"max_steps", "max_volume", "max_positions"})

#: Every module that reports the protected position in a payload or decision.
POSITION_SURFACES = (
    adaptive_gguf_engine,
    approval_gate_manifest,
    cloud_structural_diagnostics,
    developer_mode_config,
    governed_workflows,
    live_trading_test_harness,
    market_desk_strategy_session,
    master_release_readiness,
    mt5_account_view,
    mt5_dispatch,
    mt5_live_projection,
    mt5_live_session_runner,
    mt5_official_order_control,
    session_3h_adaptive_controller,
    session_gate_readiness,
    session_preflight_orchestrator,
    skill_tree_engine,
)

def _module_offenders(root: Path) -> list[str]:
    """Return every ``file:line`` under ``root`` that hard-codes governance."""
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if path.resolve() == CANONICAL_MODULE.resolve():
            continue
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                if node.value in PINNED_LITERALS:
                    offenders.append(f"{rel}:{node.lineno}")
                elif (
                    isinstance(node.value, str)
                    and ("127.0.0.1:" in node.value or "localhost:" in node.value)
                    and any(f":{port}" in node.value for port in PINNED_PORTS)
                ):
                    offenders.append(f"{rel}:{node.lineno}")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names = {t.id for t in targets if isinstance(t, ast.Name)}
                if names & GOVERNANCE_NAMES and isinstance(node.value, ast.Constant):
                    offenders.append(f"{rel}:{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                positional = list(node.args.args) + list(node.args.kwonlyargs)
                defaults = list(node.args.defaults) + [
                    d for d in node.args.kw_defaults if d is not None
                ]
                for arg, default in zip(positional[-len(defaults) :], defaults):
                    if arg.arg in GOVERNANCE_DEFAULT_PARAMETERS and isinstance(
                        default, ast.Constant
                    ):
                        offenders.append(f"{rel}:{default.lineno}")
            elif isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values):
                    if (
                        isinstance(key, ast.Constant)
                        and key.value in BACKEND_LABEL_KEYS
                        and isinstance(value, ast.Constant)
                        and value.value == "paper"
                    ):
                        offenders.append(f"{rel}:{value.lineno}")
            elif isinstance(node, ast.ImportFrom):
                # A governance value must come from the governance module, never
                # through another module's re-export.
                source = (node.module or "").rsplit(".", 1)[-1]
                if source != CANONICAL_MODULE.stem and any(
                    alias.name in GOVERNANCE_NAMES for alias in node.names
                ):
                    offenders.append(f"{rel}:{node.lineno}")
    return sorted(set(offenders))


def test_governance_module_is_the_only_declaration() -> None:
    """Every pinned value is written once, in the governance module."""
    assert mt5_governance.RESERVED_BROKER_POSITION == EXPECTED_TICKET
    assert mt5_governance.PROTECTED_POSITION_ID == EXPECTED_POSITION_ID
    assert mt5_governance.MAX_STEPS_PER_CALL == EXPECTED_STEPS
    assert mt5_governance.HARD_MAX_VOLUME == EXPECTED_MAX_VOLUME
    assert mt5_governance.HARD_MAX_POSITIONS == EXPECTED_MAX_POSITIONS
    assert _module_offenders(APP_ROOT) == []


def test_restart_plan_is_pinned_once() -> None:
    """The staged restart map, its PIDs, ports and health URLs share one source."""
    assert {
        name: details["port"]
        for name, details in mt5_governance.EXPECTED_RESTART_SERVICES.items()
    } == EXPECTED_RESTART_PORTS
    assert {
        name: details["pid"]
        for name, details in mt5_governance.EXPECTED_RESTART_SERVICES.items()
    } == EXPECTED_RESTART_PIDS
    assert mt5_governance.EXPECTED_RESTART_PLAN == {
        "niblit-core": EXPECTED_RESTART_PIDS["niblit-core"],
        "mcp-gateway": EXPECTED_RESTART_PIDS["niblit-mcp-gateway"],
    }



def test_declared_re_exports_resolve_to_the_canonical_object() -> None:
    """``governed_workflows`` is the one re-export tests and scripts consume.

    Its names must be the canonical objects, not copies. Modules under ``app`` may
    not route through it; the scanner rejects that.
    """
    assert governed_workflows.PROTECTED_POSITION_ID is mt5_governance.PROTECTED_POSITION_ID
    assert governed_workflows.DEFAULT_TRADING_BACKEND is mt5_governance.DEFAULT_TRADING_BACKEND
    assert governed_workflows.EXPECTED_RESTART_SERVICES is (
        mt5_governance.EXPECTED_RESTART_SERVICES
    )


def test_every_surface_reports_the_same_governance_value() -> None:
    """No surface can drift, because they all resolve the one constant."""
    mismatched = {
        module.__name__: getattr(module, "PROTECTED_POSITION_ID", "<missing>")
        for module in POSITION_SURFACES
        if getattr(module, "PROTECTED_POSITION_ID", "<missing>") != EXPECTED_POSITION_ID
    }
    assert mismatched == {}
    # These modules import the collection object itself, so sharing is identity.
    assert broker_evidence.DEMO_SCHEMA_VERSIONS is mt5_governance.DEMO_SCHEMA_VERSIONS
    assert demo_verification.DEMO_SCHEMA_VERSIONS is mt5_governance.DEMO_SCHEMA_VERSIONS
    assert fx_sizing.LONG_SIDES is mt5_governance.LONG_SIDES
    assert pretrade_risk.SHORT_SIDES is mt5_governance.SHORT_SIDES
    assert mode_state.ALLOWED_MODES[0] == mt5_governance.DEFAULT_TRADING_BACKEND

    caps = {
        "operator.HARD_MAX_VOLUME": operator.HARD_MAX_VOLUME,
        "operator.HARD_MAX_POSITIONS": operator.HARD_MAX_POSITIONS,
        "sim_api.HARD_MAX_VOLUME": sim_api.HARD_MAX_VOLUME,
        "sim_api.HARD_MAX_POSITIONS": sim_api.HARD_MAX_POSITIONS,
        "developer_mode.max_steps": developer_mode_config.build_developer_mode_profile(
            max_steps=10_000
        )["max_steps_per_call"],
        "pattern_cognition.MAX_STEPS_PER_CALL": pattern_cognition.MAX_STEPS_PER_CALL,
        "adaptive_gguf_engine.MAX_STEPS_PER_CALL": adaptive_gguf_engine.MAX_STEPS_PER_CALL,
        "instrument_spec.SYMBOL_TRADE_MODE_FULL": instrument_spec.SYMBOL_TRADE_MODE_FULL,
    }
    assert caps == {
        "operator.HARD_MAX_VOLUME": EXPECTED_MAX_VOLUME,
        "operator.HARD_MAX_POSITIONS": EXPECTED_MAX_POSITIONS,
        "sim_api.HARD_MAX_VOLUME": EXPECTED_MAX_VOLUME,
        "sim_api.HARD_MAX_POSITIONS": EXPECTED_MAX_POSITIONS,
        "developer_mode.max_steps": EXPECTED_STEPS,
        "pattern_cognition.MAX_STEPS_PER_CALL": EXPECTED_STEPS,
        "adaptive_gguf_engine.MAX_STEPS_PER_CALL": EXPECTED_STEPS,
        "instrument_spec.SYMBOL_TRADE_MODE_FULL": mt5_governance.SYMBOL_TRADE_MODE_FULL,
    }


def test_representative_payloads_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Payloads from independent entry points carry the same governance values."""
    monkeypatch.delenv("NIBLIT_TRADING_BACKEND", raising=False)
    assert mt5_governance.trading_backend_mode() == mt5_governance.DEFAULT_TRADING_BACKEND
    assert (
        mt5_governance.build_governed_trade_request(
            symbol="XAUUSD", side="buy", volume=0.01, magic=1
        )["backend_mode"]
        == mt5_governance.DEFAULT_TRADING_BACKEND
    )
    assert (
        session_3h_adaptive_controller.DEFAULT_TRADING_BACKEND
        == mt5_governance.DEFAULT_TRADING_BACKEND
    )

    gate = approval_gate_manifest.evaluate_order_authorization_gate()
    assert gate["excluded_position_id"] == EXPECTED_POSITION_ID
    assert (
        approval_gate_manifest.evaluate_order_authorization_gate(
            candidate_position_id=EXPECTED_POSITION_ID
        )["protected_position_skipped"]
        is True
    )

    with pytest.raises(Exception) as blocked:
        mt5_dispatch.build_order_request(object(), {"position_id": EXPECTED_POSITION_ID})
    assert getattr(blocked.value, "code", None) == "protected_position"


def test_restart_manifest_matches_the_pinned_governance_map() -> None:
    """A restart plan built from the pinned snapshot validates against it."""
    observed = {
        name: {"port": details["port"], "pid": details["pid"]}
        for name, details in mt5_governance.EXPECTED_RESTART_SERVICES.items()
    }
    manifest = governed_workflows.build_restart_plan_manifest(
        observed_services=observed, change_id="governance-single-source"
    )
    assert manifest["service_set_matches"] is True
    assert manifest["pid_port_set_matches"] is True
    assert manifest["health_checks"] == mt5_governance.RESTART_HEALTH_CHECKS
    assert manifest["services"] == {
        name: details["pid"]
        for name, details in mt5_governance.EXPECTED_RESTART_SERVICES.items()
    }


def test_scan_detects_a_reintroduced_literal(tmp_path: Path) -> None:
    """The duplication scan is not vacuous: new hard-coded copies are caught."""
    package = tmp_path / "app" / "trading"
    package.mkdir(parents=True)
    (package / "clean.py").write_text(
        "from app.trading.mt5_governance import MAX_STEPS_PER_CALL, PROTECTED_POSITION_ID\n"
        "MAX_STEPS = MAX_STEPS_PER_CALL\n"
        "\n"
        "def report(max_steps=MAX_STEPS_PER_CALL):\n"
        "    return {'excluded_position_id': PROTECTED_POSITION_ID}\n",
        encoding="utf-8",
    )
    (package / "stale.py").write_text(
        'PROTECTED_POSITION_ID = "622748453"\n'
        "MAX_STEPS_PER_CALL = 16\n"
        "\n"
        "def run(max_steps=16):\n"
        "    return max_steps\n",
        encoding="utf-8",
    )
    (package / "services.py").write_text(
        'EXPECTED_RESTART_SERVICES = {"niblit-core": {"port": 8801, "pid": 18468}}\n'
        'ENDPOINT = "http://127.0.0.1:8794/healthz"\n',
        encoding="utf-8",
    )
    (package / "indirect.py").write_text(
        "from app.trading.governed_workflows import PROTECTED_POSITION_ID\n"
        "from app.trading.mt5_governance import MAX_STEPS_PER_CALL\n",
        encoding="utf-8",
    )
    (package / "labels.py").write_text(
        "def payload():\n"
        '    return {"backend_default": "paper"}\n'
        "\n"
        "def clean():\n"
        '    return {"backend_default": DEFAULT_TRADING_BACKEND}\n',
        encoding="utf-8",
    )
    (tmp_path / "app" / "custom").mkdir()
    (tmp_path / "app" / "custom" / "numeric.py").write_text(
        "RESERVED = 622748453\n", encoding="utf-8"
    )

    offenders = _module_offenders(tmp_path)

    assert offenders == [
        "app/custom/numeric.py:1",
        "app/trading/indirect.py:1",
        "app/trading/labels.py:2",
        "app/trading/services.py:1",
        "app/trading/services.py:2",
        "app/trading/stale.py:1",
        "app/trading/stale.py:2",
        "app/trading/stale.py:4",
    ]

"""Static guard: readiness and capability builders never consume terminal state.

Demo eligibility comes from the Core demo profile and nothing else, so a builder
whose name promises readiness or capabilities may not take an MT5/terminal
parameter, import ``MetaTrader5``, or probe for it. The rule is checked over the
source of every module in ``app/trading`` — including functions that do not
exist yet — rather than over a list of functions someone remembered.

A function that genuinely evaluates a *caller-supplied* live session (session
gating, not eligibility evidence) declares that with the marker below, next to
its definition, and the reason it is safe.
"""

from __future__ import annotations

import ast
import importlib
import re
import shutil
import socket
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

TRADING_DIR = Path(__file__).resolve().parents[1] / "app" / "trading"
BUILDER_NAME = re.compile(r"(readiness|capabilit)", re.IGNORECASE)
TERMINAL_NAME = re.compile(r"(?:^|_)(?:mt5|metatrader|terminal)(?:_|$)", re.IGNORECASE)
EXEMPT_MARKER = "readiness-terminal-exempt"


def _argument_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args = node.args
    names = [arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _is_mt5_import(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(alias.name.split(".")[0] == "MetaTrader5" for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module or "").split(".")[0] == "MetaTrader5"
    return False


def _imports_mt5(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if _is_mt5_import(child):
            return True
        if (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "find_spec"
            and child.args
        ):
            target = child.args[0]
            if (
                isinstance(target, ast.Constant)
                and isinstance(target.value, str)
                and target.value.split(".")[0] == "MetaTrader5"
            ):
                return True
    return False


def _violations(root: Path = TRADING_DIR) -> list[str]:
    found: list[str] = []
    for path in sorted(root.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        lines = source.splitlines()
        builders = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and BUILDER_NAME.search(node.name)
        ]
        if builders:
            for node in tree.body:
                if _is_mt5_import(node):
                    found.append(f"{path.name}: module-level MetaTrader5 import in a readiness module")
        for node in builders:
            offending = [name for name in _argument_names(node) if TERMINAL_NAME.search(name)]
            if offending:
                segment = "\n".join(lines[node.lineno - 1 : node.end_lineno])
                if EXEMPT_MARKER not in segment:
                    found.append(
                        f"{path.name}:{node.lineno} {node.name}() takes terminal state: {', '.join(offending)}"
                    )
            if _imports_mt5(node):
                found.append(f"{path.name}:{node.lineno} {node.name}() imports or probes MetaTrader5")
    return found


def test_readiness_builders_never_consume_terminal_state():
    assert _violations() == []


def test_the_guard_actually_rejects_a_terminal_parameter(tmp_path):
    """The scan must catch the pattern, so an empty result means something."""
    (tmp_path / "bad.py").write_text(
        "import importlib.util\n"
        "\n"
        "def build_readiness(mt5_installed=False):\n"
        "    return {'mt5': importlib.util.find_spec('MetaTrader5') is not None}\n",
        encoding="utf-8",
    )
    problems = _violations(tmp_path)
    assert any("mt5_installed" in problem for problem in problems)
    assert any("MetaTrader5" in problem for problem in problems)


# ---------------------------------------------------------------------------
# Differential guard: the same question gets the same answer on an operator
# machine (terminal installed, listeners up, cloudflared on PATH, demo profile
# configured) and on a bare host.
#
# Each readiness surface is called twice — every host signal forced on, then
# every signal forced off — and the payloads are compared leaf by leaf. Only
# fields declared below as host-observing diagnostics may differ. A declared
# field that does *not* move is reported too, so the allow list cannot rot into
# a blanket exemption.
# ---------------------------------------------------------------------------

EDGE_PORT_NAMES = ("niblit_core", "mcp_gateway", "gemini_mcp_edge", "niblit_cloud", "ollama")

FAKE_MT5_SOURCE = (
    '"""Stand-in for a locally installed, connected MetaTrader5 terminal."""\n'
    "CONNECTED = True\n"
    "\n"
    "\n"
    "def initialize():\n"
    "    return True\n"
    "\n"
    "\n"
    "def shutdown():\n"
    "    return True\n"
    "\n"
    "\n"
    "def account_info():\n"
    "    return None\n"
)

#: Only these may change when the terminal, loopback listeners and cloudflared
#: are toggled: the profile is held constant, so an eligibility answer that
#: moves is a host leak.
TERMINAL_SIGNAL_ALLOWED: dict[str, tuple[str, ...]] = {
    "build_end_to_end_gate_readiness": (),
    "mode_capabilities": (),
    "demo_readiness": (),
    "build_prerequisite_gate_manifest": (),
    "build_edge_and_tunnel_readiness": ("local_listeners", "cloudflared_on_path"),
}

#: Full swing, including the demo profile. The demo profile is configuration,
#: not a host property, so the fields that report it are declared explicitly.
FULL_SWING_ALLOWED: dict[str, tuple[str, ...]] = {
    "build_end_to_end_gate_readiness": (
        "gates.trading_order_dispatch.demo_profile_eligible",
        "gates.trading_order_dispatch.demo_profile_issues",
    ),
    "mode_capabilities": ("demo.available", "demo.blocker", "demo.issues"),
    "demo_readiness": ("profile",),
    "build_prerequisite_gate_manifest": (),
    "build_edge_and_tunnel_readiness": ("local_listeners", "cloudflared_on_path"),
}

_MISSING = object()


@dataclass(frozen=True)
class _ForcedSignals:
    """The signals a run was actually given, so the call is reproducible."""

    edge_ports: dict[str, int]
    public_url_path: Path
    restart_plan_path: Path


class _TerminalNotInstalled:
    """Meta-path finder that makes MetaTrader5 genuinely unimportable.

    The real package is installed on this operator machine, so the "off" leg
    cannot simply rely on it being absent; the finder is consulted first.
    """

    def find_spec(self, name, path=None, target=None):  # noqa: D401 - importer protocol
        if name.split(".")[0] == "MetaTrader5":
            raise ModuleNotFoundError("MetaTrader5 is not installed on this host", name=name)
        return None


def _closed_loopback_port() -> int:
    """Return a loopback port that refuses connections right now."""
    for _ in range(64):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = int(probe.getsockname()[1])
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                continue
        except OSError:
            return port
    raise AssertionError("could not find a closed loopback port")


def _write_demo_profile(root: Path) -> Path:
    """Write a complete Core demo profile plus the files it points at."""
    token_file = root / "demo-token"
    token_file.write_text("not-a-real-token\n", encoding="utf-8")
    key_file = root / "id_ed25519"
    key_file.write_text("not-a-real-key\n", encoding="utf-8")
    known_hosts = root / "known_hosts"
    known_hosts.write_text("127.0.0.1 ssh-ed25519 AAAA\n", encoding="utf-8")
    profile = root / "core-demo-profile.json"
    profile.write_text(
        "{\n"
        '  "schema_version": "exness-demo/1",\n'
        '  "endpoint": "http://127.0.0.1:8801",\n'
        f'  "token_file": "{token_file.as_posix()}",\n'
        '  "gateway_id": "' + "a" * 64 + '",\n'
        '  "account": {\n'
        '    "environment": "demo",\n'
        '    "broker": "Exness",\n'
        '    "server": "Exness-Demo",\n'
        '    "login": "12345678",\n'
        '    "identity": "exness:demo:12345678"\n'
        "  },\n"
        '  "ssh_peer": {\n'
        '    "host": "127.0.0.1",\n'
        '    "user": "niblit",\n'
        f'    "key_file": "{key_file.as_posix()}",\n'
        f'    "known_hosts_file": "{known_hosts.as_posix()}"\n'
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    return profile


@contextmanager
def _host_signals(monkeypatch, tmp_path: Path, *, on: bool, profile: Path | None):
    """Force every host signal on or off, proving each one really took effect."""
    from app.trading.demo_verification import profile_status

    fixed = tmp_path / "fixed"
    fixed.mkdir(exist_ok=True)
    public_url = fixed / "public-url.txt"
    public_url.write_text("https://example.invalid/tunnel\n", encoding="utf-8")
    restart_plan = fixed / "restart-plan.review.json"
    restart_plan.write_text('{"plan_status": "reviewed"}\n', encoding="utf-8")

    # Readiness environment is controlled explicitly rather than inherited.
    for name in (
        "NIBLIT_CORE_DESK_URL",
        "NIBLIT_CORE_DESK_TOKEN",
        "NIBLIT_MT5_DEMO_PROFILE",
        "NIBLIT_UI_EXE",
        "NIBLIT_EXTERNAL_TOKEN",
        "NIBLIT_RELEASE_MANIFEST",
    ):
        monkeypatch.delenv(name, raising=False)

    if on:
        fake = tmp_path / "fake-terminal"
        fake.mkdir()
        (fake / "MetaTrader5.py").write_text(FAKE_MT5_SOURCE, encoding="utf-8")
        monkeypatch.syspath_prepend(str(fake))
        monkeypatch.delitem(sys.modules, "MetaTrader5", raising=False)
        assert importlib.import_module("MetaTrader5").CONNECTED is True
        monkeypatch.setattr(shutil, "which", lambda name: "/opt/cloudflared/cloudflared" if name == "cloudflared" else None)
        assert shutil.which("cloudflared") == "/opt/cloudflared/cloudflared"
    else:
        monkeypatch.delitem(sys.modules, "MetaTrader5", raising=False)
        monkeypatch.setattr(sys, "meta_path", [_TerminalNotInstalled(), *sys.meta_path])
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("MetaTrader5")
        monkeypatch.setattr(shutil, "which", lambda name: None)
        assert shutil.which("cloudflared") is None

    # Configuration is toggled separately from the host signals, so the caller
    # decides whether the demo profile is part of this comparison.
    if profile is None:
        monkeypatch.delenv("NIBLIT_EXNESS_DEMO_PROFILE", raising=False)
        assert profile_status()["configured"] is False
    else:
        monkeypatch.setenv("NIBLIT_EXNESS_DEMO_PROFILE", str(profile))
        assert profile_status()["eligible"] is True

    listeners: list[socket.socket] = []
    edge_ports: dict[str, int] = {}
    try:
        for name in EDGE_PORT_NAMES:
            if on:
                listener = socket.socket()
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", 0))
                listener.listen(8)
                listeners.append(listener)
                edge_ports[name] = int(listener.getsockname()[1])
            else:
                edge_ports[name] = _closed_loopback_port()
        if on:
            for port in edge_ports.values():
                with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                    pass
        yield _ForcedSignals(
            edge_ports=edge_ports,
            public_url_path=public_url,
            restart_plan_path=restart_plan,
        )
    finally:
        for listener in listeners:
            listener.close()
        # The ``on`` leg imports a fake MetaTrader5. ``monkeypatch`` cannot undo
        # that import (the key did not exist when it was deleted), so drop it
        # here; any real module monkeypatch recorded is restored on teardown.
        sys.modules.pop("MetaTrader5", None)


def _surface_payloads(signals: _ForcedSignals) -> dict[str, dict]:
    """Call every readiness surface once, in-process and without a server."""
    from app.trading.approval_gate_manifest import build_prerequisite_gate_manifest
    from app.trading.demo_verification import demo_readiness
    from app.trading.governed_workflows import (
        build_edge_and_tunnel_readiness,
        build_end_to_end_gate_readiness,
    )
    from app.trading.router import _mode_capabilities

    return {
        "build_end_to_end_gate_readiness": build_end_to_end_gate_readiness(),
        "mode_capabilities": _mode_capabilities(),
        "demo_readiness": demo_readiness(),
        "build_prerequisite_gate_manifest": build_prerequisite_gate_manifest(),
        "build_edge_and_tunnel_readiness": build_edge_and_tunnel_readiness(
            public_url_path=str(signals.public_url_path),
            restart_plan_path=str(signals.restart_plan_path),
            edge_ports=dict(signals.edge_ports),
        ),
    }


def _leaves(value, prefix: str = ""):
    """Yield (dotted path, value) for every leaf; an empty mapping is a leaf."""
    if isinstance(value, dict) and value:
        for key in value:
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _leaves(value[key], child)
    else:
        yield prefix or "<root>", value


def _differences(left, right) -> list[str]:
    a = dict(_leaves(left))
    b = dict(_leaves(right))
    return sorted(
        path for path in set(a) | set(b) if a.get(path, _MISSING) != b.get(path, _MISSING)
    )


def _covers(entry: str, path: str) -> bool:
    return path == entry or path.startswith(entry + ".")


def _assert_diff_is_declared(on_payloads, off_payloads, allowed: dict[str, tuple[str, ...]]) -> None:
    assert set(on_payloads) == set(allowed), "every surface must be compared and declared"
    for surface, declared in allowed.items():
        differences = _differences(on_payloads[surface], off_payloads[surface])
        undeclared = [path for path in differences if not any(_covers(entry, path) for entry in declared)]
        assert undeclared == [], f"{surface} changed in undeclared fields: {undeclared}"
        unused = [entry for entry in declared if not any(_covers(entry, path) for path in differences)]
        assert unused == [], f"{surface} declares fields that never move: {unused}"


def test_readiness_answers_ignore_terminal_and_network_signals(monkeypatch, tmp_path):
    """With the demo profile held constant, only declared host diagnostics move."""
    profile = _write_demo_profile(tmp_path)

    with _host_signals(monkeypatch, tmp_path, on=True, profile=profile) as signals:
        on_payloads = _surface_payloads(signals)
    with _host_signals(monkeypatch, tmp_path, on=False, profile=profile) as signals:
        off_payloads = _surface_payloads(signals)

    _assert_diff_is_declared(on_payloads, off_payloads, TERMINAL_SIGNAL_ALLOWED)
    # The eligibility answers themselves are identical, not merely similar.
    assert on_payloads["mode_capabilities"]["demo"]["available"] is True
    assert off_payloads["mode_capabilities"] == on_payloads["mode_capabilities"]
    assert off_payloads["build_end_to_end_gate_readiness"] == on_payloads["build_end_to_end_gate_readiness"]
    # No readiness answer may quote a build directory from this machine.
    assert "NiblitAIOS" not in str(on_payloads["build_prerequisite_gate_manifest"])
    assert on_payloads["build_prerequisite_gate_manifest"]["gates"][
        "ui_launch_and_screenshot_approval"
    ]["ui_exe_configured"] is False


def test_every_signal_toggled_differs_only_in_declared_fields(monkeypatch, tmp_path):
    """Everything on (including a valid demo profile) versus everything off."""
    profile = _write_demo_profile(tmp_path)

    with _host_signals(monkeypatch, tmp_path, on=True, profile=profile) as signals:
        on_payloads = _surface_payloads(signals)
    with _host_signals(monkeypatch, tmp_path, on=False, profile=None) as signals:
        off_payloads = _surface_payloads(signals)

    _assert_diff_is_declared(on_payloads, off_payloads, FULL_SWING_ALLOWED)
    assert on_payloads["mode_capabilities"]["live"]["available"] is False
    assert off_payloads["mode_capabilities"]["live"]["available"] is False


def test_the_differential_rejects_undeclared_drift_and_dead_allowances():
    """An empty diff must mean something, so the comparison is proven to bite."""
    with pytest.raises(AssertionError, match="undeclared"):
        _assert_diff_is_declared(
            {"surface": {"declared": 1, "terminal": "connected"}},
            {"surface": {"declared": 2, "terminal": "absent"}},
            {"surface": ("declared",)},
        )
    with pytest.raises(AssertionError, match="never move"):
        _assert_diff_is_declared(
            {"surface": {"declared": 1, "stale": True}},
            {"surface": {"declared": 2, "stale": True}},
            {"surface": ("declared", "stale")},
        )

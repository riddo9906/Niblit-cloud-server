from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

#: Set to True exactly when the guard redirected pytest's temp root.
TEMP_ROOT_REDIRECTED = False


READINESS_ENV_VARS = (
    "NIBLIT_EXNESS_DEMO_PROFILE",
    "NIBLIT_MT5_DEMO_PROFILE",
    "NIBLIT_CORE_DESK_URL",
    "NIBLIT_CORE_DESK_TOKEN",
)


@pytest.fixture
def allow_readiness_env() -> dict[str, str]:
    """Opt a test out of the hermetic environment, returning the host values it sees.

    Requesting this fixture is the only way to see ambient readiness
    configuration: a test that needs a real profile or Core desk endpoint asks
    for it explicitly instead of inheriting whatever this machine happens to
    export.
    """
    return {name: os.environ[name] for name in READINESS_ENV_VARS if name in os.environ}


@pytest.fixture(autouse=True)
def _hermetic_readiness_env(request, monkeypatch) -> None:
    """Keep readiness answers host-independent by default.

    Demo eligibility and Core desk reachability are read from the environment,
    so an operator machine with a configured profile would otherwise change test
    outcomes. Every test starts with those variables cleared; tests that need
    them set either opt in with ``allow_readiness_env`` or set their own values.
    """
    if "allow_readiness_env" in request.fixturenames:
        return
    for name in READINESS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _getuser() -> str:
    import getpass
    return getpass.getuser()


def _probe_pytest_temp_root() -> Path | None:
    """Return the pytest temp root if it is writable, or None if it is not."""
    temproot = Path(tempfile.gettempdir()) / f"pytest-of-{_getuser()}"
    try:
        testdir = temproot / f"pytest-probe-{os.getpid()}"
        testdir.mkdir(parents=True, exist_ok=True)
        testdir.rmdir()
        return temproot
    except OSError:
        return None


def _redirect_temp_root(fallback: Path) -> None:
    """Redirect pytest's internal temp directory to *fallback*."""
    global TEMP_ROOT_REDIRECTED
    temproot = Path(tempfile.gettempdir()) / f"pytest-of-{_getuser()}"
    try:
        fallback.mkdir(parents=True, exist_ok=True)
        tempfile.tempdir = str(fallback)
        os.environ["TMPDIR"] = str(fallback)
        os.environ["TMP"] = str(fallback)
        os.environ["TEMP"] = str(fallback)
        TEMP_ROOT_REDIRECTED = True
    except OSError as exc:
        raise RuntimeError(
            f"pytest temp root failed for both:\n"
            f"  original: {temproot}\n"
            f"  fallback: {fallback}\n"
            f"original error: {exc}"
        )


# -------------------------------------------------------------------
# Guard execution — runs at import, before pytest_configure and before
# any tmp_path fixture is used.
# -------------------------------------------------------------------
_probed = _probe_pytest_temp_root()
if _probed is None:
    fallback = Path("D:/NiblitAIOS/tmp")
    try:
        _redirect_temp_root(fallback)
    except RuntimeError:
        raise
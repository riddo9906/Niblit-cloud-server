"""Single accessor for the process-local GGUF model used by trading components.

Both the trade validator and the reasoning service need the same three things:
a model manager, the active model id, and the SHA-256 of the weights the model
loaded. Duplicating that bootstrap in each component produced two answers to
"which model produced this?"; this module is the one owner.

Nothing here invents identity: an unresolvable weights path yields an empty
digest, which consumers must treat as unknown provenance.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

_model_manager: Any | None = None
_model_lock = threading.Lock()
_bootstrap_failed = False
_weights_cache: dict[str, str] = {}
_weights_lock = threading.Lock()


def register_model_manager(manager: Any | None) -> None:
    """Adopt the application's model manager as the one trading owner.

    The running app discovers and loads the GGUF models; a trading component
    must observe that manager, never construct a second one from config. Two
    managers meant two loads and two answers to "which model produced this?":
    the config-derived copy had an empty model map, so every advisory request
    abstained as ``advisor_model_unavailable`` while inference was healthy.
    """
    global _model_manager, _bootstrap_failed
    if manager is None:
        return
    with _model_lock:
        _model_manager = manager
        _bootstrap_failed = False


def get_model_manager() -> Any | None:
    """Return the shared model manager, or ``None`` when it is unavailable."""
    global _model_manager, _bootstrap_failed
    with _model_lock:
        if _model_manager is not None:
            return _model_manager
        if _bootstrap_failed:
            return None
        logger.warning(
            'Trading model access: no application manager registered; '
            'constructing a config-derived manager (models may be empty)')
        try:
            from app.config import get_config
            from app.main import ModelManager

            config = get_config()
            _model_manager = ModelManager(
                config.model_map, config.default_model, config=config
            )
        except Exception as exc:
            logger.warning("Trading model access unavailable: %s", exc)
            _bootstrap_failed = True
            return None
        return _model_manager


def model_manager_available() -> bool:
    """True when a manager has already been constructed for this process."""
    return _model_manager is not None


def active_model_id(model: Any) -> str:
    try:
        return str(model.get_active_model_id() or "")
    except Exception as exc:
        logger.warning("Trading model access: cannot resolve model id: %s", exc)
        return ""


def weights_sha256(model: Any, model_id: str) -> str:
    """SHA-256 of the weights file backing ``model_id``; ``""`` when unknown."""
    if not model_id:
        return ""
    with _weights_lock:
        cached = _weights_cache.get(model_id)
    if cached is not None:
        return cached
    path = ""
    try:
        engines = getattr(model, "_engines", None)
        if isinstance(engines, dict):
            engine = engines.get(model_id)
            path = (
                getattr(engine, "model_path", "")
                or getattr(engine, "path", "")
                or ""
            )
    except Exception:
        path = ""
    digest = ""
    if path:
        try:
            hasher = hashlib.sha256()
            with open(str(path), "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
        except OSError as exc:
            logger.warning("Trading model access: cannot digest weights %s: %s", path, exc)
    with _weights_lock:
        _weights_cache[model_id] = digest
    return digest


def reset_model_access() -> None:
    """Drop cached manager/state. Tests and deliberate model reloads only."""
    global _model_manager, _bootstrap_failed
    with _model_lock:
        _model_manager = None
        _bootstrap_failed = False
    with _weights_lock:
        _weights_cache.clear()

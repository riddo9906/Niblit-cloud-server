"""R16 Phase B — GGUF market cognition as the *producer* of proposals.

The pipeline used to take a ``TradeProposal`` from ``lean_bridge`` (already
carrying a side, an entry, a stop and a target) and ask the model only whether
it approved. The model therefore never decided anything: Lean decided, and the
model rubber-stamped. A proposal "derived" from that verdict was Lean's own
proposal restated.

This module inverts that. The model reads the *evidence* and decides whether to
support an entry, decline it, or abstain. Lean's output is evidence — candidate
geometry the model is reasoning about — not a decision.

Ownership of the stages:

======================  =====================================================
Stage                   Owner
======================  =====================================================
Evidence                ``market_adapter`` / ``market_intelligence`` / ``lean_bridge``
Reasoning               GGUF model runtime (this module)
Proposal contract       ``reasoning_proposal`` (``niblit.market-reasoning-proposal/1``)
Governance              Niblit core constitutional layer (never Cloud)
Risk                    ``risk_engine`` (deterministic)
Authorization           ``authority`` (derived, never asserted)
Execution               Core human ticket -> demo adapter
======================  =====================================================

What the model may and may not say
----------------------------------
The model emits only its reasoning result::

    {"action": "support_entry" | "decline_entry" | "abstain",
     "confidence": 0.0-1.0,
     "rationale": "...",
     "evidence_used": ["snap-...", "state-...", "lean-..."],
     "abstained": false,
     "abstention_reason": ""}

Provenance is **not** the model's to claim. ``proposal_id``, ``model``,
``issued_at``, ``expires_at`` and ``provenance`` are injected by this module
from the running runtime, so a model cannot assert which model it is, when it
spoke, or which trace it belongs to. A payload that tries to claim those fields
is rejected rather than overwritten, because silently replacing a model's claim
would hide it. Anything resembling an authorisation (``approved``,
``execution_authorized``, ...) is likewise passed through to the contract, which
rejects it.

Failure is explicit. Missing inference, timeout, transport absence, unusable
output, evidence outside the bundle, an expired proposal, a replay or an
abstention each have their own machine-readable status and none of them is an
approval.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from . import gguf_validator as gv
from .models import (
    GGUFValidation,
    MarketSnapshot,
    MarketState,
    PortfolioState,
    TradeProposal,
)
from .reasoning_proposal import (
    STATUS_ABSTAINED as PROPOSAL_STATUS_ABSTAINED,
    STATUS_VALID as PROPOSAL_STATUS_VALID,
    ProposalResult,
    get_proposal_registry,
    parse_reasoning_proposal,
)

# ── explicit, machine-readable generation outcomes ───────────────────────────

STATUS_GENERATED = "generated"
STATUS_NO_TRANSPORT = "no_transport_configured"
STATUS_RESPONSE_NOT_JSON = "response_not_json"
STATUS_EVIDENCE_OUTSIDE_BUNDLE = "evidence_outside_bundle"
STATUS_RESERVED_FIELD_CLAIMED = "reserved_field_claimed_by_model"
STATUS_ABSTENTION_INCONSISTENT = "abstention_inconsistent"

# Transport names are explicit; there is no silent substitution between them.
TRANSPORT_EMBEDDED = "embedded"
TRANSPORT_SERVER = "server"

_ALLOWED_ACTIONS = frozenset({"support_entry", "decline_entry", "abstain"})

# Keys the model emits that this module maps onto contract fields itself.
_CONSUMED_MODEL_FIELDS = frozenset({"action", "evidence_used", "rationale"})

# Fields the module itself owns. A model that emits one of these is not asked
# again with the field removed: the output is rejected so nothing is hidden.
_RESERVED_FIELDS = frozenset(
    {
        "schema_version",
        "proposal_id",
        "source_decision_id",
        "model",
        "provenance",
        "issued_at",
        "expires_at",
        "recommendations",
        "reasoning_summary",
    }
)

# A support recommendation below this confidence is not a positive reasoning
# verdict. The model may still have produced a structurally valid proposal.
MIN_SUPPORT_CONFIDENCE = gv._MIN_APPROVAL_CONFIDENCE

_DEFAULT_TIMEOUT_SECONDS = 45.0
_DEFAULT_TTL_SECONDS = 180.0
_PRODUCER = "niblit.cloud.trading.gguf"

# Model-file version tags are derived once per process: hashing multi-gigabyte
# weights on every cycle would dominate the cycle cost.
_version_cache: dict[str, str] = {}
_version_lock = threading.Lock()


class ProposalRuntimeError(RuntimeError):
    """The model runtime is not available, with an explicit reason code."""

    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class ModelRuntime:
    """A resolved model runtime.

    ``model_id`` and ``model_version`` are read from the runtime itself (the
    loaded model or the server's own ``/v1/models`` response), never from a
    configuration label alone.
    """

    transport: str
    model_id: str
    model_version: str
    endpoint: str = ""
    model_path: str = ""
    n_ctx: int = 0
    n_params: int = 0

    def identity(self) -> dict[str, str]:
        return {"id": self.model_id, "version": self.model_version}

    def to_dict(self) -> dict[str, Any]:
        return {
            "transport": self.transport,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "endpoint": self.endpoint,
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "n_params": self.n_params,
        }


@dataclass(frozen=True)
class ProposalGeneration:
    """Result of one reasoning attempt.

    ``proposal`` is present only when the model produced output that satisfies
    the full contract. ``validation`` is the reasoning-stage verdict *derived*
    from that proposal; it is still advisory and authorises nothing.
    """

    status: str
    validation: GGUFValidation
    proposal: ProposalResult | None = None
    issues: tuple[str, ...] = ()
    model_id: str = ""
    model_version: str = ""
    transport: str = ""
    latency_ms: float = 0.0
    evidence_refs: tuple[str, ...] = ()
    abstained: bool = False

    @property
    def accepted(self) -> bool:
        return self.proposal is not None and self.proposal.accepted

    @property
    def proposal_status(self) -> str:
        return self.proposal.status if self.proposal is not None else self.status

    @property
    def recommends_entry(self) -> bool:
        if self.proposal is None or self.proposal.proposal is None:
            return False
        if self.proposal.proposal.abstained:
            return False
        return any(
            item.action == "support_entry"
            for item in self.proposal.proposal.recommendations
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "accepted": self.accepted,
            "advisory_only": True,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "transport": self.transport,
            "latency_ms": round(self.latency_ms, 3),
            "evidence_refs": list(self.evidence_refs),
            "abstained": self.abstained,
            "issues": list(self.issues),
            "proposal": self.proposal.to_dict() if self.proposal else None,
            "validation": self.validation.to_dict(),
        }


# ── configuration ────────────────────────────────────────────────────────────


def _inference_timeout() -> float:
    raw = (os.getenv("NIBLIT_GGUF_PROPOSAL_TIMEOUT_SECONDS") or "").strip()
    if not raw:
        return _DEFAULT_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else _DEFAULT_TIMEOUT_SECONDS


def _server_url() -> str:
    for name in ("NIBLIT_GGUF_SERVER_URL", "LOCAL_MODEL_ENDPOINT"):
        value = (os.getenv(name) or "").strip().rstrip("/")
        if value:
            return value
    return ""


def _configured_model_id() -> str:
    for name in ("NIBLIT_GGUF_MODEL_ID", "DEFAULT_MODEL_ID", "LOCAL_MODEL_ID"):
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return ""


def _model_version_tag(path: str) -> str:
    """Return a truthful version tag for the weights actually being served.

    An operator-recorded ``NIBLIT_GGUF_MODEL_VERSION`` wins (it may name a
    release). Otherwise the tag is the SHA-256 prefix of the model file, which
    is evidence about the exact bytes served rather than a label.
    """
    recorded = (os.getenv("NIBLIT_GGUF_MODEL_VERSION") or "").strip()
    if recorded:
        return recorded
    if not path or not os.path.isfile(path):
        return "unversioned"
    with _version_lock:
        cached = _version_cache.get(path)
        if cached:
            return cached
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    tag = "sha256:" + digest.hexdigest()[:16]
    with _version_lock:
        _version_cache[path] = tag
    return tag


def _http_json(url: str, payload: Mapping[str, Any] | None = None, *, timeout: float = 10.0) -> Any:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - loopback/inference endpoint
        body = response.read(4 * 1024 * 1024)
    return json.loads(body.decode("utf-8"))


def resolve_runtime() -> ModelRuntime:
    """Resolve the model runtime, or raise with an explicit reason code.

    Transport selection is deterministic and reported, never silent:

    * ``NIBLIT_GGUF_TRANSPORT`` explicitly selects ``embedded`` or ``server``;
    * otherwise an importable ``llama_cpp`` means ``embedded``;
    * otherwise a configured server URL means ``server``;
    * otherwise there is no transport and inference is unavailable.
    """
    explicit = (os.getenv("NIBLIT_GGUF_TRANSPORT") or "").strip().lower()
    url = _server_url()

    if explicit and explicit not in (TRANSPORT_EMBEDDED, TRANSPORT_SERVER):
        raise ProposalRuntimeError(
            STATUS_NO_TRANSPORT, f"unknown_transport:{explicit}"
        )

    if explicit == TRANSPORT_SERVER or (not explicit and not _embedded_available()):
        if not url:
            raise ProposalRuntimeError(STATUS_NO_TRANSPORT, "gguf_server_url_not_configured")
        return _resolve_server_runtime(url)

    return _resolve_embedded_runtime()


def _embedded_available() -> bool:
    try:
        import llama_cpp  # noqa: F401
    except Exception:
        return False
    return True


def _resolve_embedded_runtime() -> ModelRuntime:
    try:
        from app.config import get_config
        from app.main import ModelManager
    except Exception as exc:  # pragma: no cover - import environment failure
        raise ProposalRuntimeError(STATUS_NO_TRANSPORT, f"embedded_import_failed:{type(exc).__name__}")

    try:
        config = get_config()
        manager = ModelManager(config.model_map, config.default_model, config=config)
        model_id = manager.get_active_model_id() or ""
    except Exception as exc:
        raise ProposalRuntimeError(
            STATUS_NO_TRANSPORT, f"embedded_model_unresolved:{type(exc).__name__}"
        )
    if not model_id:
        raise ProposalRuntimeError(STATUS_NO_TRANSPORT, "no_active_embedded_model")

    model_path = ""
    try:
        model_path = str(config.model_map.get(model_id, "") or "")
    except Exception:
        model_path = ""
    return ModelRuntime(
        transport=TRANSPORT_EMBEDDED,
        model_id=model_id,
        model_version=_model_version_tag(model_path),
        model_path=model_path,
    )


def _resolve_server_runtime(url: str) -> ModelRuntime:
    try:
        models = _http_json(url + "/v1/models", timeout=10.0)
    except Exception as exc:
        raise ProposalRuntimeError(
            STATUS_NO_TRANSPORT, f"gguf_server_unreachable:{type(exc).__name__}"
        )

    entries = models.get("data") if isinstance(models, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ProposalRuntimeError(STATUS_NO_TRANSPORT, "gguf_server_reported_no_models")

    expected = _configured_model_id()
    identifiers = [str(item.get("id") or "") for item in entries if isinstance(item, Mapping)]
    identifiers = [item for item in identifiers if item]
    if not identifiers:
        raise ProposalRuntimeError(STATUS_NO_TRANSPORT, "gguf_server_model_id_missing")
    if expected:
        if expected not in identifiers:
            raise ProposalRuntimeError(
                STATUS_NO_TRANSPORT, f"configured_model_not_served:{expected}"
            )
        model_id = expected
    else:
        model_id = identifiers[0]

    entry = next(
        (item for item in entries if isinstance(item, Mapping) and str(item.get("id")) == model_id),
        {},
    )
    meta = entry.get("meta") if isinstance(entry, Mapping) else None
    meta = meta if isinstance(meta, Mapping) else {}

    model_path = ""
    n_ctx = 0
    try:
        props = _http_json(url + "/props", timeout=5.0)
        if isinstance(props, Mapping):
            model_path = str(props.get("model_path") or "")
            raw_ctx = props.get("n_ctx") or props.get("default_generation_settings", {}).get("n_ctx")
            n_ctx = int(raw_ctx or 0)
    except Exception:
        model_path = ""
    if not n_ctx:
        try:
            n_ctx = int(meta.get("n_ctx") or 0)
        except (TypeError, ValueError):
            n_ctx = 0

    return ModelRuntime(
        transport=TRANSPORT_SERVER,
        model_id=model_id,
        model_version=_model_version_tag(os.path.normpath(model_path) if model_path else ""),
        endpoint=url,
        model_path=model_path,
        n_ctx=n_ctx,
        n_params=int(meta.get("n_params") or 0),
    )


# ── evidence bundle ──────────────────────────────────────────────────────────

_PROMPT_TEMPLATE = """You are Niblit's market-reasoning engine. Decide only whether the supplied evidence supports opening a trade. You do not authorise execution; deterministic governance and risk stages decide that.

Reply with ONLY a JSON object. No prose, no markdown fences.

Schema:
{{"action": "support_entry" | "decline_entry" | "abstain",
  "confidence": <number 0.0-1.0>,
  "rationale": "<one sentence>",
  "evidence_used": [<one or more of the allowed reference ids below>],
  "abstained": <true|false>,
  "abstention_reason": "<required when abstained is true>"}}

Rules:
- Use only these evidence reference ids: {refs}
- If the evidence is insufficient, contradictory or ambiguous, choose "abstain" and set "abstained": true with a reason.
- Do not emit approval, permission or execution fields.
- Do not emit proposal_id, model, provenance, timestamps or recommendations.

Evidence:
{evidence}
"""


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _evidence_ref(prefix: str, value: Any) -> str:
    return f"{prefix}-{hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()[:12]}"


def _candidate_summary(candidate: TradeProposal) -> dict[str, Any]:
    """Lean output, described as evidence the model reasons *about*."""
    return {
        "symbol": candidate.symbol,
        "side": candidate.side,
        "entry_price": candidate.entry_price,
        "stop_loss": candidate.stop_loss,
        "take_profit": candidate.take_profit,
        "expected_risk_reward": round(float(candidate.expected_risk_reward), 4),
        "confidence": round(float(candidate.confidence), 4),
        "algorithm": candidate.algorithm,
        "rationale": candidate.rationale[:400],
    }


def build_evidence_bundle(
    *,
    snapshot: MarketSnapshot,
    state: MarketState,
    portfolio: PortfolioState,
    candidates: Sequence[TradeProposal] = (),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the evidence payload and the reference ids it exposes.

    Every id is a content address over the facts in the matching entry, so a
    proposal's ``evidence_refs`` can be checked against the bundle it was
    produced from.
    """
    entries: list[dict[str, Any]] = []
    refs: list[str] = []

    # Reference ids are content addresses over the exact facts exposed below,
    # so the same observation keeps the same id across calls.
    snapshot_facts = {
        "symbol": snapshot.symbol,
        "timeframe": snapshot.timeframe,
        "latest_price": snapshot.latest_price,
        "atr": snapshot.atr,
        "bid_ask_spread": snapshot.bid_ask_spread,
        "candle_count": len(snapshot.candles),
        "latest_volume": snapshot.latest_volume,
        "observed_at": snapshot.timestamp,
    }
    snapshot_ref = _evidence_ref("snap", snapshot_facts)
    refs.append(snapshot_ref)
    entries.append({"ref": snapshot_ref, "kind": "market_snapshot", **snapshot_facts})

    state_ref = _evidence_ref("state", state.to_dict())
    refs.append(state_ref)
    entries.append({"ref": state_ref, "kind": "market_state", **state.to_dict()})

    portfolio_ref = _evidence_ref(
        "portfolio",
        {"equity": portfolio.total_equity, "exposure": portfolio.current_exposure},
    )
    refs.append(portfolio_ref)
    entries.append(
        {
            "ref": portfolio_ref,
            "kind": "portfolio_state",
            "total_equity": portfolio.total_equity,
            "available_capital": portfolio.available_capital,
            "open_positions": portfolio.open_positions,
            "current_exposure": portfolio.current_exposure,
            "daily_pnl": portfolio.daily_pnl,
        }
    )

    for index, candidate in enumerate(candidates):
        summary = _candidate_summary(candidate)
        candidate_ref = _evidence_ref(f"lean{index}", summary)
        refs.append(candidate_ref)
        entries.append({"ref": candidate_ref, "kind": "lean_candidate", **summary})

    return entries, refs


def _missing_evidence(
    snapshot: MarketSnapshot | None,
    state: MarketState | None,
    portfolio: PortfolioState | None,
) -> list[str]:
    missing: list[str] = []
    if snapshot is None:
        missing.append("market_snapshot")
    else:
        if not snapshot.candles:
            missing.append("market_snapshot.candles")
        price = snapshot.latest_price
        if (
            price is None
            or isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not math.isfinite(float(price))
            or float(price) <= 0
        ):
            missing.append("market_snapshot.latest_price")
    if state is None:
        missing.append("market_state")
    elif not isinstance(state.symbol, str) or not state.symbol.strip():
        missing.append("market_state.symbol")
    if portfolio is None:
        missing.append("portfolio_state")
    elif (
        not isinstance(portfolio.total_equity, (int, float))
        or not math.isfinite(float(portfolio.total_equity))
        or float(portfolio.total_equity) <= 0
    ):
        missing.append("portfolio_state.total_equity")
    return missing


# ── inference ────────────────────────────────────────────────────────────────


def _chat_server(runtime: ModelRuntime, prompt: str, timeout: float) -> str:
    body = {
        "model": runtime.model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 400,
        "response_format": {"type": "json_object"},
    }
    payload = _http_json(
        runtime.endpoint + "/v1/chat/completions", body, timeout=max(timeout, 5.0)
    )
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError("inference_response_without_choices")
    message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("inference_response_without_content")
    return content


def _chat_embedded(runtime: ModelRuntime, prompt: str) -> str:
    from app.config import get_config
    from app.main import ModelManager

    config = get_config()
    manager = ModelManager(config.model_map, config.default_model, config=config)
    response = manager.chat(
        model_id=runtime.model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=400,
    )
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("inference_response_without_content")
    return text


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if "```json" in stripped:
        return stripped.split("```json", 1)[1].split("```", 1)[0].strip()
    if "```" in stripped:
        return stripped.split("```", 1)[1].split("```", 1)[0].strip()
    return stripped


class GGUFProposalGenerator:
    """Produces ``niblit.market-reasoning-proposal/1`` records by inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: list[ProposalGeneration] = []
        self._max_history = 200
        self._last: ProposalGeneration | None = None

    # ── public API ──────────────────────────────────────────────────────────

    def generate(
        self,
        *,
        symbol: str,
        timeframe: str,
        snapshot: MarketSnapshot | None,
        state: MarketState | None,
        portfolio: PortfolioState | None,
        candidates: Sequence[TradeProposal] = (),
        source_decision_id: str = "",
        now: float | None = None,
    ) -> ProposalGeneration:
        """Run one reasoning attempt and validate its output against the contract."""
        started = time.time()
        clock = time.time() if now is None else float(now)
        trace_id = source_decision_id or f"reasoning-{uuid.uuid4().hex[:12]}"

        missing = _missing_evidence(snapshot, state, portfolio)
        if missing:
            return self._record(
                self._failure(
                    gv.STATUS_MISSING_EVIDENCE,
                    "Reasoning evidence is incomplete: " + ", ".join(missing),
                    warnings=tuple(f"missing:{name}" for name in missing),
                    latency_ms=(time.time() - started) * 1000.0,
                )
            )

        assert snapshot is not None and state is not None and portfolio is not None
        evidence, refs = build_evidence_bundle(
            snapshot=snapshot, state=state, portfolio=portfolio, candidates=candidates
        )

        try:
            runtime = resolve_runtime()
        except ProposalRuntimeError as exc:
            return self._record(
                self._failure(
                    exc.status,
                    f"GGUF runtime unavailable: {exc.reason}",
                    warnings=(exc.reason,),
                    latency_ms=(time.time() - started) * 1000.0,
                )
            )

        prompt = _PROMPT_TEMPLATE.format(
            refs=", ".join(refs), evidence=json.dumps(evidence, indent=1, default=str)
        )

        try:
            text = self._infer(runtime, prompt)
        except FutureTimeout:
            return self._record(
                self._failure(
                    gv.STATUS_TIMEOUT,
                    "Reasoning inference timed out",
                    warnings=("reasoning_timeout",),
                    model_id=runtime.model_id,
                    model_version=runtime.model_version,
                    transport=runtime.transport,
                    evidence_refs=tuple(refs),
                    latency_ms=(time.time() - started) * 1000.0,
                )
            )
        except Exception as exc:
            return self._record(
                self._failure(
                    gv.STATUS_INFERENCE_ERROR,
                    f"Reasoning inference failed: {type(exc).__name__}",
                    warnings=("reasoning_inference_error", type(exc).__name__),
                    model_id=runtime.model_id,
                    model_version=runtime.model_version,
                    transport=runtime.transport,
                    evidence_refs=tuple(refs),
                    latency_ms=(time.time() - started) * 1000.0,
                )
            )

        latency_ms = (time.time() - started) * 1000.0
        return self._record(
            self._interpret(
                text=text,
                runtime=runtime,
                symbol=symbol,
                timeframe=timeframe,
                refs=refs,
                trace_id=trace_id,
                clock=clock,
                latency_ms=latency_ms,
            )
        )

    def get_last(self) -> ProposalGeneration | None:
        with self._lock:
            return self._last

    def get_history(self, limit: int = 50) -> list[ProposalGeneration]:
        with self._lock:
            return self._history[-limit:]

    def status(self) -> dict[str, Any]:
        with self._lock:
            last = self._last.to_dict() if self._last else None
            return {
                "generation_count": len(self._history),
                "min_support_confidence": MIN_SUPPORT_CONFIDENCE,
                "advisory_only": True,
                "last": last,
            }

    # ── internals ───────────────────────────────────────────────────────────

    def _infer(self, runtime: ModelRuntime, prompt: str) -> str:
        timeout = _inference_timeout()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf-proposal")
        try:
            if runtime.transport == TRANSPORT_SERVER:
                future = executor.submit(_chat_server, runtime, prompt, timeout)
            else:
                future = executor.submit(_chat_embedded, runtime, prompt)
            try:
                return future.result(timeout=timeout)
            except FutureTimeout:
                future.cancel()
                raise
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _interpret(
        self,
        *,
        text: str,
        runtime: ModelRuntime,
        symbol: str,
        timeframe: str,
        refs: Sequence[str],
        trace_id: str,
        clock: float,
        latency_ms: float,
    ) -> ProposalGeneration:
        try:
            parsed = json.loads(_strip_fences(text))
        except (json.JSONDecodeError, ValueError):
            return self._failure(
                STATUS_RESPONSE_NOT_JSON,
                "Reasoning response was not parseable JSON",
                warnings=("reasoning_parse_error",),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )

        if not isinstance(parsed, Mapping):
            return self._failure(
                STATUS_RESPONSE_NOT_JSON,
                "Reasoning response was not a JSON object",
                warnings=("response_not_object",),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )

        claimed = sorted(set(parsed) & _RESERVED_FIELDS)
        if claimed:
            return self._failure(
                STATUS_RESERVED_FIELD_CLAIMED,
                "Model attempted to claim runtime-owned provenance fields",
                warnings=tuple(f"model_claimed:{name}" for name in claimed),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )

        action = parsed.get("action")
        if not isinstance(action, str) or action.strip() not in _ALLOWED_ACTIONS:
            return self._failure(
                gv.STATUS_INVALID_RESPONSE,
                "Reasoning response contained no recognised action",
                warnings=("action_unrecognised",),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )
        action = action.strip()

        abstained = parsed.get("abstained")
        if not isinstance(abstained, bool):
            return self._failure(
                gv.STATUS_INVALID_RESPONSE,
                "Reasoning response omitted a boolean 'abstained'",
                warnings=("abstained_not_boolean",),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )
        if abstained != (action == "abstain"):
            return self._failure(
                STATUS_ABSTENTION_INCONSISTENT,
                "Reasoning response action and abstention disagree",
                warnings=(f"action:{action}", f"abstained:{abstained}"),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )

        evidence_used = parsed.get("evidence_used")
        if not isinstance(evidence_used, list) or not evidence_used:
            return self._failure(
                STATUS_EVIDENCE_OUTSIDE_BUNDLE,
                "Reasoning response cited no evidence",
                warnings=("evidence_not_provided",),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )
        outside = [str(item) for item in evidence_used if item not in refs]
        if outside:
            return self._failure(
                STATUS_EVIDENCE_OUTSIDE_BUNDLE,
                "Reasoning response cited evidence outside the supplied bundle",
                warnings=tuple(f"evidence_outside_bundle:{item}" for item in outside),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
            )

        payload: dict[str, Any] = {
            # runtime-owned provenance, authoritative and never model-supplied
            "schema_version": "niblit.market-reasoning-proposal/1",
            "proposal_id": uuid.uuid4().hex,
            "source_decision_id": trace_id,
            "model": runtime.identity(),
            "provenance": {"producer": _PRODUCER, "trace_id": trace_id},
            "issued_at": clock,
            "expires_at": clock + _DEFAULT_TTL_SECONDS,
            # model-produced reasoning
            "evidence_refs": [str(item) for item in evidence_used],
            "confidence": parsed.get("confidence"),
            "abstained": abstained,
            "recommendations": (
                []
                if abstained
                else [
                    {
                        "action": action,
                        "symbol": symbol,
                        "rationale": str(parsed.get("rationale") or "")[:800],
                        "confidence": parsed.get("confidence"),
                        "timeframe": timeframe,
                    }
                ]
            ),
        }
        if parsed.get("abstention_reason") is not None:
            payload["abstention_reason"] = parsed.get("abstention_reason")
        if parsed.get("rationale") is not None:
            payload["reasoning_summary"] = str(parsed.get("rationale"))[:800]
        # Any other model key (including authority fields) goes to the contract
        # untouched so its own rejection rules apply.
        # ``action``, ``evidence_used`` and ``rationale`` have already been
        # mapped onto contract fields; they are consumed, not unknown.
        for key, value in parsed.items():
            if key not in payload and key not in _CONSUMED_MODEL_FIELDS:
                payload[key] = value

        result = parse_reasoning_proposal(payload, now=clock)
        if result.proposal is not None:
            outcome = get_proposal_registry().register(result.proposal)
            if outcome != "accepted":
                return self._failure(
                    outcome,
                    f"Reasoning proposal rejected by the registry: {outcome}",
                    warnings=(f"registry:{outcome}",),
                    model_id=runtime.model_id,
                    model_version=runtime.model_version,
                    transport=runtime.transport,
                    evidence_refs=tuple(result.proposal.evidence_refs),
                    latency_ms=latency_ms,
                    proposal=result,
                )
        if not result.accepted:
            return self._failure(
                result.status,
                "Reasoning output did not satisfy the proposal contract",
                warnings=tuple(result.issues),
                model_id=runtime.model_id,
                model_version=runtime.model_version,
                transport=runtime.transport,
                evidence_refs=tuple(refs),
                latency_ms=latency_ms,
                proposal=result,
            )

        is_abstention = result.status == PROPOSAL_STATUS_ABSTAINED
        validation = self._validation_from_proposal(
            result=result,
            model_id=runtime.model_id,
            abstained=is_abstention,
        )
        status = (
            PROPOSAL_STATUS_ABSTAINED
            if is_abstention
            else PROPOSAL_STATUS_VALID
            if result.status == PROPOSAL_STATUS_VALID
            else result.status
        )
        return ProposalGeneration(
            status=status,
            validation=validation,
            proposal=result,
            issues=tuple(result.issues),
            model_id=runtime.model_id,
            model_version=runtime.model_version,
            transport=runtime.transport,
            latency_ms=latency_ms,
            evidence_refs=tuple(result.proposal.evidence_refs if result.proposal else refs),
            abstained=is_abstention,
        )

    @staticmethod
    def _validation_from_proposal(
        *, result: ProposalResult, model_id: str, abstained: bool
    ) -> GGUFValidation:
        """Derive the reasoning-stage verdict from the validated proposal.

        This is a *derived advisory* verdict: it reports what the model said,
        it does not authorise the trade. An abstention is never an approval.
        """
        proposal = result.proposal
        confidence = float(proposal.confidence) if proposal else 0.0
        summary = proposal.reasoning_summary if proposal else ""
        evidence = tuple(proposal.evidence_refs) if proposal else ()

        if proposal is None:
            return GGUFValidation(
                approved=False,
                confidence=0.0,
                risk_level="critical",
                warnings=tuple(result.issues),
                reason="No usable reasoning proposal",
                status=result.status,
                model_id=model_id,
            )

        if abstained:
            return GGUFValidation(
                approved=False,
                confidence=0.0,
                risk_level="medium",
                warnings=("model_abstained",),
                reason=proposal.abstention_reason or "Model abstained",
                status=PROPOSAL_STATUS_ABSTAINED,
                model_id=model_id,
                evidence=evidence,
            )

        supports = any(
            item.action == "support_entry" for item in proposal.recommendations
        )
        if not supports:
            return GGUFValidation(
                approved=False,
                confidence=confidence,
                risk_level="medium",
                warnings=("model_declined_entry",),
                reason=summary or "Model declined the entry",
                status=gv.STATUS_MODEL_REJECTED,
                model_id=model_id,
                evidence=evidence,
            )

        if confidence < MIN_SUPPORT_CONFIDENCE:
            return GGUFValidation(
                approved=False,
                confidence=confidence,
                risk_level="medium",
                warnings=("support_confidence_below_threshold",),
                reason=(
                    f"Model support confidence {confidence:.2f} is below the required "
                    f"{MIN_SUPPORT_CONFIDENCE:.2f}"
                ),
                status=gv.STATUS_CONFIDENCE_TOO_LOW,
                model_id=model_id,
                evidence=evidence,
            )

        # Positive only because every weaker branch above returned first; the
        # approval is read off the verdict instead of being asserted.
        verdict = gv.STATUS_APPROVED
        return GGUFValidation(
            approved=verdict == gv.STATUS_APPROVED,
            confidence=confidence,
            risk_level="medium",
            warnings=(),
            reason=summary or "Model supports the entry",
            status=verdict,
            model_id=model_id,
            evidence=evidence,
        )

    def _failure(
        self,
        status: str,
        reason: str,
        *,
        warnings: tuple[str, ...] = (),
        model_id: str = "",
        model_version: str = "",
        transport: str = "",
        evidence_refs: tuple[str, ...] = (),
        latency_ms: float = 0.0,
        proposal: ProposalResult | None = None,
    ) -> ProposalGeneration:
        validation = GGUFValidation(
            approved=False,
            confidence=0.0,
            risk_level="critical",
            warnings=tuple(warnings),
            reason=reason,
            status=status,
            model_id=model_id,
        )
        return ProposalGeneration(
            status=status,
            validation=validation,
            proposal=proposal,
            issues=tuple(warnings),
            model_id=model_id,
            model_version=model_version,
            transport=transport,
            latency_ms=latency_ms,
            evidence_refs=evidence_refs,
            abstained=False,
        )

    def _record(self, generation: ProposalGeneration) -> ProposalGeneration:
        with self._lock:
            self._last = generation
            self._history.append(generation)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history:]
        return generation


# ── singleton ────────────────────────────────────────────────────────────────

_generator: GGUFProposalGenerator | None = None
_generator_lock = threading.Lock()


def get_proposal_generator() -> GGUFProposalGenerator:
    global _generator
    with _generator_lock:
        if _generator is None:
            _generator = GGUFProposalGenerator()
    return _generator

# R16 Phase 1 — Safety and Governance Remediation

> Historical phase record. The `0.0.0.0:8000` default described below was the pre-remediation state; current local runtime sets `NIBLIT_CLOUD_BIND_HOST=127.0.0.1` and `NIBLIT_PORT=8791` via `config/runtime.r23.json`.

Status: implemented, tested locally. No live trading was enabled, no broker
order was submitted and no broker credential was changed in this phase.

This document records actual behaviour after the Phase 1 corrections. Where it
disagrees with older material, this document and the code are authoritative.

## 1. GGUF trade validation now fails closed

`app/trading/gguf_validator.py` previously returned `approved=True` from three
fallback paths (model unavailable `0.5`, parse error `0.4`, inference error
`0.3`). It now returns an explicit rejection for every non-success outcome.

`GGUFValidation` gained three fields: `status` (machine-readable outcome),
`model_id` (which model produced the verdict) and `evidence` (which inputs were
used). They are additive with defaults, so existing constructors still work.

| Condition | Old behaviour | New behaviour |
|---|---|---|
| No model manager / model import fails | `approved=True`, `confidence=0.5` | `approved=False`, `status=model_unavailable` |
| No active model id | (not checked) | `approved=False`, `status=model_unavailable` |
| Active model id lookup raises | (not checked) | `approved=False`, `status=model_unavailable` |
| Missing snapshot / state / portfolio / proposal fields | Prompt filled with zeros and sent | `approved=False`, `status=missing_evidence`, no inference attempted |
| Zero-equity portfolio | Sent to model as `Equity: 0.0` | `approved=False`, `status=missing_evidence` |
| Response is not JSON | `approved=True`, `confidence=0.4` | `approved=False`, `status=parse_error` |
| JSON is not an object | `approved=True` (or crash) | `approved=False`, `status=invalid_response` |
| `approve` missing or not a boolean | Coerced with `bool()` | `approved=False`, `status=invalid_response` |
| `confidence` missing, non-numeric, NaN or outside 0–1 | Silently defaulted to 0.5 | `approved=False`, `status=invalid_response` |
| `risk_level` not one of low/medium/high/critical | Accepted verbatim | `approved=False`, `status=invalid_response` |
| `warnings` not a list of strings | Stringified | `approved=False`, `status=invalid_response` |
| `reason` not a string | Stringified | `approved=False`, `status=invalid_response` |
| Inference raises | `approved=True`, `confidence=0.3` | `approved=False`, `status=inference_error` |
| Inference exceeds timeout | Unbounded call | `approved=False`, `status=timeout` |
| Model says `approve: false` | `approved=False` | unchanged |
| Model approves below 0.60 confidence | `approved=True` | `approved=False`, `status=approval_confidence_below_threshold` |
| Model approves with `risk_level: critical` | `approved=True` | `approved=False`, `status=critical_risk` |
| Valid approval | `approved=True` | `approved=True`, `status=approved`, `model_id` recorded |

The timeout is `NIBLIT_GGUF_VALIDATION_TIMEOUT_SECONDS` (default 20 s).
Thresholds are module constants (`_MIN_APPROVAL_CONFIDENCE = 0.6`,
`_ALLOWED_RISK_LEVELS`), not environment-tunable knobs.

### Pipeline fallback removal

`TradingPipeline.run_cycle()` previously substituted
`GGUFValidation(approved=True, confidence=0.5)` and
`RiskAssessment(allowed=True)` when those stages produced no result. Stage 6 now
blocks instead: `trade_intent.status = "blocked"`,
`reason = "validation_or_risk_unavailable"`, `approved = False`, and the
Freqtrade stage records `skipped`.

`TradeIntentFactory.create()` no longer accepts `approved_override`. Approval is
computed as `validation.approved and risk.allowed` with no caller escape hatch.

### What this does **not** mean

The GGUF validator is an advisory gate on a demo-oriented pipeline. It is not
connected to a live broker decision path, and an approval is not an order
authorisation: `FreqtradeAdapter.execute()` still unconditionally returns
`execution_blocked`. Delivery still requires an existing Core human ticket plus
`NIBLIT_CORE_DESK_TOKEN`, with `FREQTRADE_ENABLED=1`.

## 2. Niblit governance approval is evidence-derived

`modules/lean_algo_manager.py::_governance_snapshot()` previously:

* defaulted `constitution_passed` to `True` and swallowed every subsystem
  exception with a bare `pass`;
* passed hard-coded `confidence: 0.7`, `temporal_coherent: True` and
  `governance_approved: True` into the constitutional validator;
* derived `stability_score` from a constant-zero pressure before the pressure
  had been measured.

Now it accepts the decision confidence as an argument
(`_governance_snapshot(confidence=...)`) and:

* records per-subsystem evidence state in `evidence`
  (`ok` / `insufficient_evidence` / `unavailable` / `error:<Type>`);
* builds the constitutional context only from values actually read from live
  subsystems, plus the supplied decision confidence;
* sets `constitution_evaluated=True` only when stability, coherence and
  confidence evidence are all present;
* leaves `constitution_passed=False` when the layer is unavailable, errors, or
  lacks evidence, and records why in `violated_laws`.

`_determine_runtime_mode()` now returns `lockdown` unless a verdict was actually
evaluated and passed. Lockdown sets `hold_only: true` and
`max_position_size: 0.0` in the published envelope. Status display defaults also
changed from "passed" to "blocked" when the field is absent.

Schema v2 gained two additive governance fields: `constitution_evaluated` and
`evidence`. Existing consumers ignore unknown keys.

### Envelope write bug fixed

`_write_json()` used `Path.rename`, which raises `FileExistsError` on Windows
when the destination exists. The envelope write failed silently, so a mode
escalation to `lockdown` could leave a stale `normal` envelope on disk. It now
uses `os.replace` and logs write failures at warning level.

## 3. `/trading/*` authentication

Before: every trading route was reachable anonymously on the configured bind
(default `0.0.0.0:8000`), including `POST /trading/trade/execute`,
`POST /trading/pipeline/pause` and `POST /trading/trade/proposal`.

Now: `app/trading/auth.py` provides a router-level FastAPI dependency
(`require_trading_auth`) applied to the whole `/trading` prefix.

* `NIBLIT_TRADING_API_TOKEN` unset or shorter than 32 characters → every
  trading route returns **503** `trading_auth_not_configured`.
* Missing, wrong-scheme or wrong bearer token → **401** `trading_auth_required`
  with `WWW-Authenticate: Bearer`.
* Valid token → the route executes as before.

No default token, demo token or hard-coded secret exists. Comparison uses
`secrets.compare_digest` on equal-length inputs. The dependency resolves before
the handler body, so an unauthorised request never creates an intent, consumes a
Core ticket or pauses/resumes the pipeline.

`NIBLIT_CLOUD_BIND_HOST` now defaults to `127.0.0.1` (fixed 2026-12-17); deployments that need remote access set `0.0.0.0` explicitly.
The authentication boundary is
required regardless.

## 4. Verification

Local commands and results (Windows, Python 3.14, pytest 9.2):

```
cd Niblit-cloud-server
python -m pytest tests/test_r16_gguf_fail_closed.py tests/test_r16_trading_auth.py \
  tests/test_trading_pipeline.py -q --basetemp=.pytest-r16
# 113 passed

python -m pytest tests/test_cognitive_runtime.py -q --basetemp=.pytest-r16
# 80 passed

cd ../Niblit
./niblit-env/Scripts/python.exe -m pytest tests/test_r16_governance_fail_closed.py \
  test_phase_omega_7_execution_envelope.py -q --basetemp=.pytest-r16
# 54 passed

./niblit-env/Scripts/python.exe -m pytest tests/test_niblit_ui_launcher.py \
  test_unified_runtime_architecture.py test_unified_runtime_hypothesis_loop.py \
  test_hypothesis_engine.py -q --basetemp=.pytest-r16
# passed (see Phase 1 report for the count)
```

Deterministic strategy behaviour is unchanged: no module under
`modules/strategy_manager.py`, `modules/market_regime_evidence.py` or
`modules/funded_risk.py` was modified. The independent risk engine
(`app/trading/risk_engine.py`) is unchanged and still gates every intent
alongside validation.

## 4a. Reasoning authority (26 November 2026)

This section records the architecture work that follows from §1. Where it
disagrees with earlier text, this section and the code are authoritative.

### 4a.1 Advisory proposal contract

`app/trading/reasoning_proposal.py` implements
`niblit.market-reasoning-proposal/1`. A model opinion now crosses a boundary as
a validated, versioned proposal rather than a bare boolean. The contract
requires a proposal id, source decision id, model id **and** version, evidence
references, structured recommendations, confidence and uncertainty, an explicit
abstention with a reason, a validity window and provenance.

| Condition | Behaviour |
|---|---|
| Payload carries `approved`, `execution_authorized`, `governance_approved`, `risk_approved`, … | `authority_field_rejected`, including inside recommendations |
| Unsupported `schema_version` | `unsupported_schema` |
| Unknown top-level field | `unknown_fields` (rejected, not ignored) |
| Missing required field, wrong type, invalid range | `malformed` |
| Missing/duplicate/invalid evidence reference | `invalid_evidence_refs` |
| Missing model version or provenance trace id | `invalid_provenance` |
| `issued_at` in the future, or `expires_at` not after `issued_at` | `invalid_provenance` |
| Expired proposal | `expired` |
| Same proposal id, same content | `duplicate` |
| Same proposal id, different content | `replay` |
| `abstained: true` with a reason | accepted as `abstained`; recommends nothing |

`proposal_from_validation()` extends the existing `GGUFValidation` into this
contract rather than introducing a second verdict type. An unavailable model or
timeout becomes an abstention with `confidence = 0.0` — no confidence is
invented. Unparseable or invalid model output produces no proposal at all.

### 4a.2 Per-stage decision authority

`app/trading/authority.py` replaces the single `TradeIntent.approved`
interpretation with independent statuses:

```
reasoning → proposal → governance → risk → authorization → execution → reconciliation
```

`execution_authorized` is **derived**, never asserted by a caller. It is true
only when reasoning approved, the proposal (when present) is `valid`, governance
is not blocking, and risk approved. The adapter-facing `approved` field is
retained as a projection of `execution_authorized` so existing consumers keep
working.

Key boundaries, all tested:

- a positive model verdict alone does not authorise;
- risk approval alone does not authorise;
- an abstained or expired proposal blocks authorisation;
- an explicit governance rejection or unevaluated governance blocks;
- authorisation does not imply broker confirmation (`broker_status` and
  `reconciliation_status` are `not_attempted` until the adapter acts).

**Governance ownership:** Cloud has no governance authority. The constitutional
verdict is produced by Niblit core and reaches Cloud through the human-ticket
flow. The governance stage is therefore recorded as `not_applicable` with its
owner named, not as approved.

### 4a.3 Verification (local, Windows, Python 3.14.6, pytest 9.2.0)

```
python -m pytest tests/test_r16_reasoning_authority.py tests/test_r16_gguf_fail_closed.py \
  tests/test_r16_trading_auth.py tests/test_trading_pipeline.py -q --basetemp=.pytest-r16
# 166 passed
```

No live trading was enabled, no broker order was submitted and no execution
safeguard was removed. The execution adapter still unconditionally returns
`execution_blocked` for a bare intent.

## 5. Remaining gaps (not addressed in this phase)

* No model-identity or prompt/response hash traceability is persisted to
  durable storage; `model_id` and `evidence` are in-memory only.
* The GGUF verdict is not consumed by any trading strategy or risk module.
* `POST /trading/trade/validate` still accepts only proposal fields, so with
  fail-closed evidence checks it now always reports `missing_evidence`.
  A future change must add explicit evidence fields rather than relax the gate.
* `correlated_exposure` still has no producer; `funded_preflight` is still
  called with `policy=None`.
* 0 of 50 Niblit requirements are pinned; no lockfiles exist in either repo.

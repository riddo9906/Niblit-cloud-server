"""Cloud inference HTTP surface (R21 embeddings).

Mounted on the existing Cloud application; this is not a second service. Errors
are RFC 9457 `application/problem+json` documents so Core can branch on `type`
and never has to parse a message. A model identity mismatch is refused rather
than silently served with different weights.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.inference.embeddings import (
    CONTRACT,
    EmbeddingUnavailable,
    get_embedding_service,
)
from app.inference import telemetry
from app.inference.artifact_identity import ArtifactChangedError, inspect_gguf_artifact
from app.inference.gguf_metadata import GGUFMetadataError, inspect_gguf_metadata
from app.inference.model_manifest import ModelManifestError, read_model_manifest
from app.security import require_core_service_access

router = APIRouter(prefix="/v1", tags=["inference"])


def _problem(status: int, problem_type: str, title: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status, media_type="application/problem+json", content={
        "type": f"https://niblit.local/problems/{problem_type}",
        "title": title,
        "status": status,
        "detail": detail,
        "niblit_pillar": "cloud",
    })


class EmbeddingRequest(BaseModel):
    contract: str = CONTRACT
    input: list[str] = Field(min_length=1, max_length=64)
    input_kind: Literal["query", "passage", "text"] = "passage"
    model_id: str | None = None


@router.get("/embeddings/model")
def embedding_identity() -> Any:
    identity = get_embedding_service().identity()
    status = 200 if identity.get("ready") else 503
    return JSONResponse(status_code=status, content=identity)


@router.post("/embeddings")
def create_embeddings(payload: EmbeddingRequest) -> Any:
    if payload.contract != CONTRACT:
        return _problem(422, "contract-mismatch", "Unsupported embedding contract",
                        f"expected {CONTRACT}, received {payload.contract}")
    service = get_embedding_service()
    identity = service.identity()
    if payload.model_id and payload.model_id != identity["model_id"]:
        return _problem(409, "model-identity-mismatch", "Embedding model mismatch",
                        f"Cloud serves {identity['model_id']!r}, request asked "
                        f"{payload.model_id!r}")
    if not identity.get("ready"):
        return _problem(503, "embedding-model-unavailable", "Embedding model unavailable",
                        str(identity.get("error") or "model not loaded"))
    try:
        with telemetry.span("cloud.embedding.generate",
                            **{"niblit.inputs": len(payload.input),
                               "niblit.model_id": identity["model_id"]}):
            return service.embed(payload.input, kind=payload.input_kind)
    except EmbeddingUnavailable as exc:
        return _problem(503, exc.code.replace("_", "-"), "Embedding inference failed", exc.detail)
    except ValueError as exc:
        return _problem(422, "invalid-embedding-request", "Invalid embedding request", str(exc))


__all__ = ["router"]


@router.get("/models/{model_id}/identity", dependencies=[Depends(require_core_service_access)])
def model_artifact_identity(
    model_id: str,
    request: Request,
    include_weights_digest: bool = False,
) -> Any:
    """Return a model identity; large-file SHA-256 is explicitly opt-in.

    The default path is metadata-only. When requested, the digest is computed
    incrementally and cached against path, size, mtime and file index. No model
    is loaded or started by this endpoint.
    """
    manager = getattr(request.app.state, "model_manager", None)
    if manager is None:
        return _problem(503, "model-manager-unavailable", "Model manager unavailable",
                        "Cloud has no active model manager")
    try:
        residency = manager.model_residency_info(model_id)
        if not residency.get("available"):
            return _problem(404, "model-not-found", "Model not found",
                            f"No registered GGUF model matches {model_id!r}")

        model_path = manager.model_artifact_path(model_id)
        if not model_path:
            return _problem(503, "model-artifact-path-unavailable",
                            "Model artifact unavailable",
                            "Cloud could not resolve the registered model artifact")
        artifact = inspect_gguf_artifact(model_path, include_sha256=False)
        try:
            gguf_metadata = inspect_gguf_metadata(model_path)
            gguf_metadata_status = "observed"
            gguf_metadata_issue = None
        except GGUFMetadataError as exc:
            gguf_metadata = None
            gguf_metadata_status = "unavailable"
            gguf_metadata_issue = exc.code
        runtime_descriptor = manager.runtime_descriptor(model_id)
        result: dict[str, Any] = {
            "schema": "niblit.model-artifact/1",
            "model_id": model_id,
            "registry_owner": "niblit-cloud-server ModelManager",
            "registered": True,
            "residency": residency,
            "context_limit": manager.model_context_limit(model_id),
            "runtime_options": manager.runtime_options_for_model(model_id),
            "runtime_descriptor": runtime_descriptor,
            "model_manifest": (
                (runtime_descriptor.get("engine") or {}).get("model_manifest")
                if isinstance(runtime_descriptor.get("engine"), dict) else None
            ),
            "gguf_metadata": gguf_metadata,
            "gguf_metadata_status": gguf_metadata_status,
            "gguf_metadata_issue": gguf_metadata_issue,
            "runtime": None,
            "artifact": {key: value for key, value in artifact.items() if key != "file_index"},
            "runtime_weights_match": None,
        }
        if not include_weights_digest:
            return result

        identity = manager.engine_identity(model_id)

        runtime_digest = identity.get("weights_sha256")
        runtime_file_identity = identity.get("weights_file_identity") or {}
        runtime_digest_unchanged = bool(identity.get("weights_file_unchanged_since_digest"))
        artifact = inspect_gguf_artifact(model_path, include_sha256=False)
        same_file_snapshot = (
            runtime_file_identity.get("file_size_bytes") == artifact["file_size_bytes"]
            and runtime_file_identity.get("file_mtime_ns") == artifact["file_mtime_ns"]
            and runtime_file_identity.get("file_index") == artifact.get("file_index")
        )
        if runtime_digest and runtime_digest_unchanged and same_file_snapshot:
            artifact.update(
                sha256=str(runtime_digest),
                digest_status="verified_runtime_identity",
                digest_cached=False,
            )
        else:
            artifact = inspect_gguf_artifact(model_path, include_sha256=True)

        result["runtime"] = {
            key: identity.get(key)
            for key in ("backend", "runtime_version", "running", "model_file",
                        "n_ctx", "n_threads", "n_gpu_layers")
            if key in identity
        }
        result["artifact"] = {
            key: value for key, value in artifact.items() if key != "file_index"
        }
        result["runtime_weights_match"] = (
            str(runtime_digest) == artifact["sha256"] if runtime_digest else None
        )
        if isinstance(identity.get("model_manifest"), dict):
            result["model_manifest"] = dict(identity["model_manifest"])
        result["verification_scope"] = "registered_file_at_inspection_time"
        return result
    except ArtifactChangedError as exc:
        return _problem(409, "model-artifact-changed", "Model artifact changed",
                        str(exc))
    except FileNotFoundError:
        return _problem(404, "model-artifact-not-found", "Model artifact not found",
                        "The registered GGUF file is no longer available")
    except Exception as exc:
        return _problem(503, "model-identity-unavailable", "Model identity unavailable",
                        type(exc).__name__)


@router.get(
    "/model-manifests/{manifest_id}",
    dependencies=[Depends(require_core_service_access)],
)
def get_model_manifest(manifest_id: str) -> Any:
    """Return a content-addressed manifest after verifying its canonical digest."""
    try:
        return read_model_manifest(manifest_id)
    except ModelManifestError as exc:
        status = 409 if "integrity" in str(exc) or "tampering" in str(exc) else 404
        return _problem(
            status,
            "model-manifest-integrity-failed" if status == 409 else "model-manifest-not-found",
            "Model manifest verification failed" if status == 409 else "Model manifest not found",
            str(exc),
        )


# ── Core-authored memory derivatives ────────────────────────────────────────
# Cloud stores derivative vectors only (``docs/MEMORY_OWNERSHIP.md``): Core
# authors the memory and its 384-d e5 vector, Cloud indexes it. The route is
# authenticated as the Core service, and every refusal keeps a stable reason so
# Core can branch without parsing prose. Nothing here re-embeds the text.
_DERIVATIVE_STORE_FAILURES = frozenset(
    {
        "vector_rejected",
        "derivative_write_failed",
        "source_lookup_failed",
        "embedding_unavailable",
        "vector_store_unavailable",
    }
)


class DerivativeProposalRequest(BaseModel):
    """The ``to_index_payload()`` document Core emits for a memory proposal."""

    model_config = {"extra": "allow"}

    doc_id: str
    authority: str = "niblit-core"
    derived: bool = True
    source_doc_id: str
    text_sha256: str
    vector: list[float]


@router.post(
    "/memory/derivatives",
    dependencies=[Depends(require_core_service_access)],
)
def store_memory_derivative(payload: DerivativeProposalRequest) -> Any:
    """Index one Core-authored derivative vector.

    ``niblit.derivative-key/1`` decides insert / idempotent retry / supersede and
    refuses a duplicate-content conflict, so a replayed batch stays idempotent
    and a second doc id for the same content is an explicit 409 instead of a
    silent duplicate.
    """
    from app.cognitive_gateway.memory_runtime import (
        REASON_DERIVATIVE_KEY_CONFLICT,
        get_memory_runtime,
    )

    receipt = get_memory_runtime().remember_derivative(payload.model_dump())
    if receipt.get("stored"):
        return JSONResponse(status_code=201, content=receipt)
    reason = str(receipt.get("reason") or "derivative_not_stored")
    if reason == REASON_DERIVATIVE_KEY_CONFLICT:
        return _problem(
            409,
            "derivative-key-conflict",
            "Derivative key conflict",
            str(receipt.get("detail") or reason),
        )
    if reason in _DERIVATIVE_STORE_FAILURES:
        return _problem(
            503,
            reason.replace("_", "-"),
            "Derivative store unavailable",
            str(receipt.get("detail") or reason),
        )
    return _problem(
        422,
        reason.replace("_", "-"),
        "Derivative proposal refused",
        str(receipt.get("detail") or reason),
    )

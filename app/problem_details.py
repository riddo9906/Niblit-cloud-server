"""RFC 9457 Problem Details for control-plane HTTP failures.

RFC 9457 (obsoletes RFC 7807) defines ``application/problem+json`` with the
members ``type``, ``title``, ``status``, ``detail`` and ``instance`` plus
extension members. A caller needs a stable machine-readable discriminator, so
every problem also carries an extension member ``code``.

Raising :class:`Problem` from a dependency or route produces the documented
media type; the generic ``{"detail": "..."}`` shape is kept for the
OpenAI-compatible routes, whose clients expect it.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

PROBLEM_MEDIA_TYPE = "application/problem+json"
PROBLEM_TYPE_BASE = "https://niblit.local/problems/"


class Problem(HTTPException):
    """An HTTP failure expressed as an RFC 9457 problem document.

    Subclasses :class:`HTTPException` so the router stays usable in any
    FastAPI app: an app that has not registered the RFC 9457 handler still
    returns a structured JSON error instead of propagating an exception, while
    apps that register it (``create_app``) get the documented media type.
    """

    def __init__(
        self,
        code: str,
        status: int,
        detail: str,
        *,
        title: str | None = None,
        instance: str = "",
        extension: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.status = status
        self.title = title or code.replace("_", " ").capitalize()
        self.instance = instance
        self.extension = dict(extension or {})
        # The human-readable detail as a string. ``HTTPException.detail`` has to
        # carry the document for frameworks that never see our handler, so the
        # prose is kept separately for the RFC 9457 response builder.
        self.detail_text = detail
        super().__init__(
            status_code=status,
            detail=problem_document(
                code, status, detail, title=self.title,
                instance=instance, extension=self.extension,
            ),
            headers={"WWW-Authenticate": extension["WWW-Authenticate"]}
            if extension and "WWW-Authenticate" in extension else None,
        )


def problem_document(
    code: str,
    status: int,
    detail: str,
    *,
    title: str | None = None,
    instance: str = "",
    extension: dict[str, Any] | None = None,
) -> dict[str, Any]:
    document: dict[str, Any] = {
        "type": f"{PROBLEM_TYPE_BASE}{code}",
        "title": title or code.replace("_", " ").capitalize(),
        "status": status,
        "detail": detail,
        "code": code,
    }
    if instance:
        document["instance"] = instance
    document.update(extension or {})
    return document


async def _problem_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, Problem)
    return JSONResponse(
        status_code=exc.status,
        media_type=PROBLEM_MEDIA_TYPE,
        # A 401 must still carry WWW-Authenticate: dropping it here would tell
        # a client the failure is unauthenticated without saying how to fix it.
        headers=dict(exc.headers or {}),
        content=problem_document(
            exc.code,
            exc.status,
            getattr(exc, "detail_text", str(exc.detail)),
            title=exc.title,
            instance=exc.instance or request.url.path,
            extension=exc.extension,
        ),
    )


def register_problem_handlers(app: FastAPI) -> None:
    """Register the RFC 9457 handler for :class:`Problem`."""
    app.add_exception_handler(Problem, _problem_handler)

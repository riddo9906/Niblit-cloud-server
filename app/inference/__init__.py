"""Inference runtimes owned by Niblit Cloud.

Two backends exist and they are not interchangeable:

* ``app.main.GGUFEngine`` — in-process llama-cpp-python bindings.
* :mod:`app.inference.llama_server` — a supervised ``llama-server`` process
  (the official llama.cpp HTTP runtime), used when the Python binding is not
  installed or when the operator explicitly selects it.

Selection is explicit (``NIBLIT_CLOUD_INFERENCE_BACKEND``). There is no silent
fallback between them: a process that answers HTTP is not the same thing as a
model that loaded, and the runtime that actually produced a token is recorded
in the evidence.
"""

from .llama_server import (
    InferenceRuntimeError,
    LlamaServerEngine,
    LlamaServerRuntime,
    resolve_server_binary,
)

__all__ = [
    "InferenceRuntimeError",
    "LlamaServerEngine",
    "LlamaServerRuntime",
    "resolve_server_binary",
]

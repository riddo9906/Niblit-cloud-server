"""Central local GGUF model registry — ONE authoritative source.

Discovers the three required local GGUF models from the authoritative model
directory (NIBLIT_GGUF_MODEL_DIR). No filesystem scanning beyond that
directory; no downloads; no Ollama substitution.

Canonical IDs:
    qwen2.5-coder-14b  large coding assistant (separate sidecar)
    qwen2.5-coder-3b   primary reasoning/coding model
    qwen2.5-7b         mid-size general/coding model
    qwen3-4b           general reasoning model
    qwen3-1.7b         light reasoning model
    gemma3-4b-it       instruction-tuned multilingual model
    llama3.2-1b        lightweight summarization agent
    qwen2.5-0.5b       lightweight classification/context agent
    qwen2.5-0.5b-behaviour  behaviour-tuned 0.5B (behaviour LoRA v1), served on CPU

Aliases are TRUTHFUL:
    llama3 -> llama3.2-1b   (an actual Llama family model — never Qwen)
    qwen3  -> qwen3-4b      (an actual Qwen3 model — never Qwen2.5)

Companion artifacts such as multimodal projectors (``mmproj``) are NOT text
models: they are skipped explicitly instead of being guessed into a canonical ID.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Keep the development default under the repository while allowing packaged
# deployments to set NIBLIT_GGUF_MODEL_DIR explicitly. Discovery never scans
# beyond this directory and never guesses an unmatched file.
DEFAULT_GGUF_DIR = os.getenv("DEFAULT_GGUF_DIR") or str(Path(__file__).resolve().parents[1] / "models")

PRIMARY_MODEL_ID = "qwen2.5-coder-3b"
LARGE_CODER_MODEL_ID = "qwen2.5-coder-14b"
SUMMARIZER_MODEL_ID = "llama3.2-1b"
CONTEXT_MODEL_ID = "qwen2.5-0.5b"
BEHAVIOUR_MODEL_ID = "qwen2.5-0.5b-behaviour"
QWEN25_7B_MODEL_ID = "qwen2.5-7b"
QWEN3_8B_MODEL_ID = "qwen3-8b"
QWEN3_4B_MODEL_ID = "qwen3-4b"
QWEN3_1_7B_MODEL_ID = "qwen3-1.7b"
GEMMA3_4B_MODEL_ID = "gemma3-4b-it"

# Configured RUNTIME context limits per model (tokens). These cap what the
# runtime will allocate regardless of training-context capability; they are a
# resource decision, not a claim about the models' maximum support.
DEFAULT_RUNTIME_CONTEXT = {
    PRIMARY_MODEL_ID: 16384,
    LARGE_CODER_MODEL_ID: 2048,  # Separate 14B sidecar starts at a measured 2K context.
    SUMMARIZER_MODEL_ID: 8192,
    CONTEXT_MODEL_ID: 4096,
    # The behaviour fine-tune is F16 (about 1 GB) and is served on CPU: that is
    # the configuration proven on the standalone 8775 llama-server. Keep it off
    # the GPU until its headroom next to the resident 3B is measured.
    BEHAVIOUR_MODEL_ID: 4096,
    QWEN25_7B_MODEL_ID: 8192,
    QWEN3_8B_MODEL_ID: 8192,
    # 4B chat carries the full Niblit prompt plus tool observations; 8K
    # overflowed in live chat, so it gets the same working context as the 3B.
    QWEN3_4B_MODEL_ID: 16384,
    QWEN3_1_7B_MODEL_ID: 8192,
    GEMMA3_4B_MODEL_ID: 8192,
}

# Measured local RX 580 Vulkan profiles. These are explicit per-model runtime
# contracts, not a global GPU-layer guess. The 14B model is externally resident
# and receives its own sidecar profile in that service's launch configuration.
DEFAULT_RUNTIME_OPTIONS: dict[str, dict[str, Any]] = {
    PRIMARY_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 6,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    SUMMARIZER_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    CONTEXT_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    BEHAVIOUR_MODEL_ID: {
        "gpu_backend": "cpu",
        "n_gpu_layers": 0,
        "n_threads": 4,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    QWEN25_7B_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 6,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    QWEN3_8B_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 6,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    QWEN3_4B_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 6,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
        # Declared fixed loopback port; the supervised llama-server runtime
        # binds this port instead of picking a random free one.
        "port": 8767,
    },
    QWEN3_1_7B_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
    GEMMA3_4B_MODEL_ID: {
        "gpu_backend": "vulkan",
        "n_gpu_layers": -1,
        "n_threads": 6,
        "n_batch": 128,
        "n_ubatch": 128,
        "use_mmap": True,
    },
}

# Filename matchers, checked case-insensitively against *.gguf names.
# Order matters: the first canonical ID whose needles ALL appear wins, so the
# more specific coder/size matchers precede the generic family ones.
_MATCHERS: list[tuple[str, tuple[str, ...]]] = [
    (LARGE_CODER_MODEL_ID, ("qwen2.5-coder", "14b")),
    (PRIMARY_MODEL_ID, ("qwen2.5-coder", "3b")),
    (QWEN25_7B_MODEL_ID, ("qwen2.5-7b",)),
    (QWEN3_8B_MODEL_ID, ("qwen3-8b",)),
    (QWEN3_1_7B_MODEL_ID, ("qwen3-1.7b",)),
    (QWEN3_4B_MODEL_ID, ("qwen3-4b",)),
    (GEMMA3_4B_MODEL_ID, ("gemma-3-4b",)),
    (SUMMARIZER_MODEL_ID, ("llama-3.2", "1b")),
    (SUMMARIZER_MODEL_ID, ("llama3.2", "1b")),
    # The behaviour fine-tune shares the qwen2.5-0.5b base, so its matcher must
    # run first or the base matcher would claim it as the context model.
    (BEHAVIOUR_MODEL_ID, ("qwen2.5-0.5b", "behaviour")),
    (CONTEXT_MODEL_ID, ("qwen2.5-0.5b",)),
]

# Non-chat artifacts that share the model directory. A multimodal projector is a
# vision companion, not a routable text model, so it is filtered before matcher
# evaluation rather than being guessed into a canonical ID.
_EXCLUDED_NAME_MARKERS: tuple[str, ...] = ("mmproj", "-lora", ".lora.")

# Longest/most specific first so ``q4_k_m`` is not reported as ``q4_k``.
_QUANT_PRIORITY: tuple[str, ...] = (
    "q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q6_k", "q8_0",
    "q3_k_m", "q2_k", "iq4_xs", "f16", "bf16", "f32",
)

_FAMILY_RULES: tuple[tuple[str, str], ...] = (
    ("qwen2.5-coder", "qwen2.5-coder"),
    ("qwen3", "qwen3"),
    ("qwen2.5", "qwen2.5"),
    ("gemma-3", "gemma3"),
    ("gemma3", "gemma3"),
    ("llama-3.2", "llama3.2"),
    ("llama3.2", "llama3.2"),
    ("llama", "llama"),
)

# A number directly followed by "b" as its own token, so "qwen2.5", "q4_k_m"
# and "f16" never contribute a parameter size.
_PARAMETER_SIZE_RE = re.compile(r"(?<![0-9a-zA-Z.])(\d+(?:\.\d+)?)b(?![0-9a-zA-Z])")

ROLE_ALIASES: dict[str, str] = {
    "default": PRIMARY_MODEL_ID,
    "primary": PRIMARY_MODEL_ID,
    "local": PRIMARY_MODEL_ID,
    # Stale generic llama.cpp provider name sent by older MCS narrators.
    # Resolve to the declared primary model; never invent a new model id.
    "llama.cpp/default": PRIMARY_MODEL_ID,
    "coder": PRIMARY_MODEL_ID,
    "large-coder": LARGE_CODER_MODEL_ID,
    "coder-14b": LARGE_CODER_MODEL_ID,
    "small-summary": SUMMARIZER_MODEL_ID,
    "summarizer": SUMMARIZER_MODEL_ID,
    "small-context": CONTEXT_MODEL_ID,
    "classifier": CONTEXT_MODEL_ID,
    # The behaviour fine-tune is never a default: reach it by its id or these.
    "behaviour": BEHAVIOUR_MODEL_ID,
    "tuned": BEHAVIOUR_MODEL_ID,
    # Truthful family alias: an explicit "llama3" request maps to the actual
    # local Llama model — never to a Qwen model.
    "llama": SUMMARIZER_MODEL_ID,
    "llama3": SUMMARIZER_MODEL_ID,
    # Qwen3 is a distinct family from Qwen2.5; the alias must stay truthful.
    "qwen3": QWEN3_4B_MODEL_ID,
    "general": QWEN3_4B_MODEL_ID,
    "reasoning": QWEN3_4B_MODEL_ID,
    "qwen3-small": QWEN3_1_7B_MODEL_ID,
    "light": QWEN3_1_7B_MODEL_ID,
    "gemma": GEMMA3_4B_MODEL_ID,
    "gemma3": GEMMA3_4B_MODEL_ID,
    "mid": QWEN25_7B_MODEL_ID,
    "coder-7b": QWEN25_7B_MODEL_ID,
    "qwen2.5-7b": QWEN25_7B_MODEL_ID,
}

RECOMMENDED_ROLE = {
    PRIMARY_MODEL_ID: "primary",
    LARGE_CODER_MODEL_ID: "large-coding-assistant",
    QWEN25_7B_MODEL_ID: "mid-coding-assistant",
    QWEN3_8B_MODEL_ID: "large-reasoning",
    QWEN3_4B_MODEL_ID: "general-reasoning",
    QWEN3_1_7B_MODEL_ID: "light-reasoning",
    GEMMA3_4B_MODEL_ID: "instruction-multilingual",
    SUMMARIZER_MODEL_ID: "summarization-agent",
    CONTEXT_MODEL_ID: "context-agent",
    BEHAVIOUR_MODEL_ID: "behaviour-fine-tune",
}

# Canonical registry ids. An explicit ``GGUF_MODELS_JSON`` map (normally set
# in the gitignored ``.env.local``) bypasses filename discovery and names model
# ids directly, so it may only use these keys: any other spelling registers a
# model no other subsystem knows about.
CANONICAL_MODEL_IDS: frozenset[str] = frozenset(RECOMMENDED_ROLE)


def unknown_model_map_keys(model_map: dict[str, Any]) -> list[str]:
    """Return the keys of an explicit model map that are not canonical ids."""
    return sorted(str(key) for key in model_map if str(key) not in CANONICAL_MODEL_IDS)


@dataclass
class LocalModelSpec:
    id: str
    provider: str = "local_gguf"
    path: str = ""
    family: str = ""
    parameter_size: str = ""
    quantization: str = ""
    file_size_bytes: int = 0
    runtime_context_limit: int = 4096
    runtime_options: dict[str, Any] = field(default_factory=dict)
    recommended_role: str = ""
    capabilities: dict[str, Any] = field(default_factory=dict)
    available: bool = False
    loaded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "provider": self.provider,
            "path": self.path,
            "family": self.family,
            "parameter_size": self.parameter_size,
            "quantization": self.quantization,
            "file_size_bytes": self.file_size_bytes,
            "runtime_context_limit": self.runtime_context_limit,
            "runtime_options": dict(self.runtime_options),
            "recommended_role": self.recommended_role,
            "capabilities": dict(self.capabilities),
            "available": self.available,
            "loaded": self.loaded,
        }


def gguf_model_dir() -> str:
    """Authoritative local GGUF directory."""
    return (os.getenv("NIBLIT_GGUF_MODEL_DIR") or DEFAULT_GGUF_DIR).strip()


def _match_canonical_id(filename: str) -> str | None:
    lowered = filename.lower()
    for canonical_id, needles in _MATCHERS:
        if all(needle in lowered for needle in needles):
            return canonical_id
    return None


def _is_excluded_artifact(filename: str) -> bool:
    lowered = filename.lower()
    return any(marker in lowered for marker in _EXCLUDED_NAME_MARKERS)


def _derive_metadata(filename: str) -> dict[str, str]:
    """Derive truthful identity metadata from the filename alone.

    Filename parsing is the only allowed source: the GGUF header is never read
    during discovery, so a malformed or hostile file cannot influence routing.
    """
    lowered = filename.lower()
    family = next((tag for rule, tag in _FAMILY_RULES if rule in lowered), "unknown")
    size_match = _PARAMETER_SIZE_RE.search(lowered)
    parameter_size = f"{size_match.group(1)}B" if size_match else "unknown"
    quantization = next((q.upper() for q in _QUANT_PRIORITY if q in lowered), "unknown")
    return {"family": family, "parameter_size": parameter_size, "quantization": quantization}


def discover_mmproj_artifacts(directory: str | None = None) -> list[str]:
    """Return paths to multimodal projector (*.gguf with 'mmproj') files in *directory*."""
    directory = directory or gguf_model_dir()
    if not directory or not os.path.isdir(directory):
        return []
    found: list[str] = []
    for filename in sorted(os.listdir(directory)):
        lowered = filename.lower()
        if lowered.endswith(".gguf") and "mmproj" in lowered:
            found.append(os.path.join(directory, filename))
    return found


def discover_local_models(directory: str | None = None) -> dict[str, LocalModelSpec]:
    """Enumerate ONLY the authoritative GGUF directory and identify models.

    Ambiguous or unmatched files are NOT guessed into a canonical ID; they are
    logged once and excluded from the executable registry.
    """
    directory = directory or gguf_model_dir()
    specs: dict[str, LocalModelSpec] = {}
    if not directory or not os.path.isdir(directory):
        logger.warning("Local GGUF directory not found: %s", directory)
        return specs

    mmproj_paths = discover_mmproj_artifacts(directory)
    required_ids = {cid for cid, _ in _MATCHERS}
    for filename in sorted(os.listdir(directory)):
        if not filename.lower().endswith(".gguf"):
            continue
        if _is_excluded_artifact(filename):
            logger.info("Skipping non-chat GGUF artifact (not a text model): %s", filename)
            continue
        full_path = os.path.join(directory, filename)
        canonical_id = _match_canonical_id(filename)
        if canonical_id is None:
            logger.info("Unidentified local GGUF (not registered): %s", filename)
            continue
        if canonical_id in specs:
            logger.warning(
                "Duplicate GGUF for %s; keeping first: %s", canonical_id, specs[canonical_id].path
            )
            continue
        meta = _derive_metadata(filename)
        try:
            size_bytes = os.path.getsize(full_path)
        except OSError:
            size_bytes = 0
        specs[canonical_id] = LocalModelSpec(
            id=canonical_id,
            path=full_path,
            family=meta["family"],
            parameter_size=meta["parameter_size"],
            quantization=meta["quantization"],
            file_size_bytes=size_bytes,
            runtime_context_limit=DEFAULT_RUNTIME_CONTEXT.get(canonical_id, 4096),
            runtime_options=dict(DEFAULT_RUNTIME_OPTIONS.get(canonical_id, {})),
            recommended_role=RECOMMENDED_ROLE.get(canonical_id, "general"),
            # File present; executability is proven on first actual load.
            available=True,
            capabilities={
                "chat": True,
                "streaming": True,
                **(
                    {"vision": True, "mmproj_path": mmproj_paths[0]}
                    if canonical_id == GEMMA3_4B_MODEL_ID and mmproj_paths
                    else {}
                ),
            },
        )
    logger.info(
        "Local GGUF discovery in %s: %d/%d required model(s) found (%s)",
        directory, len(specs), len(required_ids),
        ", ".join(sorted(specs)) or "none",
    )
    return specs


def resolve_alias(model_ref: str) -> str:
    """Resolve a known alias to its canonical ID; unknown refs pass through."""
    return ROLE_ALIASES.get(model_ref.strip().lower(), model_ref.strip())


def is_known_alias(model_ref: str) -> bool:
    return model_ref.strip().lower() in ROLE_ALIASES

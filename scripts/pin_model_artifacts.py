"""Pin each canonical model id to the GGUF artifact it was validated against.

The filename and GGUF-metadata checks in ``tests/test_env_model_map_contract.py``
cannot tell a rebuilt file from the original: a rebuild that keeps the Llama
name and size class passes both. This script records the artifact's size and
SHA-256 per canonical id, which is the only byte-level evidence the repository
can hold without shipping multi-gigabyte weights.

Re-run it after any deliberate artifact change (a quant upgrade, a new build of
the same model) and review the resulting diff: a changed digest in
``config/model-artifact-identities.json`` is the record of that change.

Ids that are not installed here keep their existing pin, so running this on a
machine with a partial model set cannot silently drop pins for the others.

Usage:
    python scripts/pin_model_artifacts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from app.inference.artifact_identity import inspect_gguf_artifact  # noqa: E402
from app.local_models import discover_local_models  # noqa: E402

PIN_PATH = REPO_ROOT / "config" / "model-artifact-identities.json"
SCHEMA = "niblit.model-artifact-identities/1"


def load_pins() -> dict[str, dict[str, object]]:
    if not PIN_PATH.exists():
        return {}
    payload = json.loads(PIN_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise SystemExit(f"{PIN_PATH} does not carry schema {SCHEMA!r}; refusing to overwrite")
    models = payload.get("models")
    if not isinstance(models, dict):
        raise SystemExit(f"{PIN_PATH} has no 'models' object; refusing to overwrite")
    return dict(models)


def main() -> int:
    pins = load_pins()
    discovered = discover_local_models()
    if not discovered:
        raise SystemExit("no local GGUF models discovered; nothing to pin")

    for canonical_id, spec in sorted(discovered.items()):
        artifact = inspect_gguf_artifact(spec.path, include_sha256=True)
        pins[canonical_id] = {
            "file_name": artifact["file_name"],
            "file_size_bytes": artifact["file_size_bytes"],
            "sha256": artifact["sha256"],
        }
        print(f"pinned {canonical_id}: {artifact['file_name']} {str(artifact['sha256'])[:12]}...")

    PIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SCHEMA, "models": dict(sorted(pins.items()))}
    PIN_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {PIN_PATH} ({len(pins)} pinned id(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

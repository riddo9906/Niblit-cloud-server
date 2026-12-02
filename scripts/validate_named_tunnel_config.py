"""Read-only validator for a staged Cloudflare named-tunnel YAML config.

Only the YAML config is read. The credentials-file target is treated as a path
string and is never opened, stat'ed, copied, or logged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.trading.governed_workflows import classify_tunnel_posture  # noqa: E402


def validate_config_file(config_path: Path, hostname: str | None = None) -> dict:
    path = config_path.resolve()
    if path.drive.lower() != "d:":
        raise ValueError("config must reside on D:\\")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config root must be a YAML mapping")
    ingress = payload.get("ingress")
    if not isinstance(ingress, list) or not ingress:
        raise ValueError("ingress must be a non-empty list")
    selected_host = hostname or next(
        (str(row.get("hostname", "")).strip() for row in ingress
         if isinstance(row, dict) and row.get("hostname")),
        "",
    )
    if not selected_host:
        raise ValueError("a hostname route is required")
    posture = classify_tunnel_posture(
        endpoint_url=f"https://{selected_host}/mcp",
        named_tunnel_config=payload,
    )
    # Do not emit the tunnel ID or credentials-file path. The validator never
    # opens the credentials file; it only confirms a D:-resident path reference.
    return {
        "status": "named_tunnel_config_valid" if posture["named_tunnel_configured"] else "named_tunnel_config_not_ready",
        "hostname": posture["hostname"],
        "tunnel_type": posture["tunnel_type"],
        "tunnel_id_format_valid": posture["tunnel_id_configured"],
        "credentials_file_path_configured": posture["credentials_file_configured"],
        "credentials_file_contents_read": False,
        "ingress_matches_127_0_0_1_8795": posture["ingress_matches_gemini_origin"],
        "final_catch_all_is_http_404": posture["catch_all_ingress_configured"],
        "cloudflared_modified": False,
        "dns_modified": False,
        "recommendation": posture["recommendation"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--hostname", help="Hostname to validate; defaults to first ingress hostname")
    args = parser.parse_args()
    try:
        result = validate_config_file(args.config, args.hostname)
    except Exception as exc:  # report type only; avoid echoing config contents
        print(json.dumps({"status": "validation_error", "error_type": type(exc).__name__}, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "named_tunnel_config_valid" else 2


if __name__ == "__main__":
    raise SystemExit(main())

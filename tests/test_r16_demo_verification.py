"""R16 Phase D — demo verification must come from the gateway, not a label.

These tests validate the *contract* applied to an untrusted status payload and
the profile diagnostics. No broker, account or credential is invented here;
without a real Core demo gateway the result is an explicit "not verified".
"""

from __future__ import annotations

import json

import pytest

from app.trading import demo_verification as dv

NOW = 1_800_000_000.0


def _status(**overrides) -> dict:
    payload = {
        "schema_version": "exness-demo/1",
        "gateway_id": "b" * 64,
        "funded_execution_enabled": False,
        "observed_at": NOW - 1,
        "account": {
            "environment": "demo",
            "broker": "Exness",
            "server": "Exness-Demo",
            "login": "12345678",
            "identity": "exness:demo:12345678",
        },
    }
    payload.update(overrides)
    return payload


def test_a_valid_demo_status_verifies():
    result = dv.validate_demo_status(_status(), now=NOW)

    assert result.verified is True
    assert result.environment == "demo"
    assert result.funded_execution_enabled is False
    assert result.broker == "Exness"
    assert result.is_fresh() is True


def test_live_environment_is_refused():
    payload = _status()
    payload["account"]["environment"] = "live"
    result = dv.validate_demo_status(payload, now=NOW)

    assert result.verified is False
    assert result.reason.startswith("environment_not_demo")


def test_unstated_environment_is_refused_not_assumed_demo():
    payload = _status()
    payload["account"].pop("environment")
    result = dv.validate_demo_status(payload, now=NOW)

    assert result.verified is False
    assert "unstated" in result.reason


def test_funded_execution_must_be_explicitly_disabled():
    result = dv.validate_demo_status(_status(funded_execution_enabled=None), now=NOW)
    assert result.verified is False
    assert result.reason == "funded_execution_not_disabled"

    result = dv.validate_demo_status(_status(funded_execution_enabled=True), now=NOW)
    assert result.verified is False


def test_stale_observation_is_refused():
    result = dv.validate_demo_status(_status(observed_at=NOW - 60), now=NOW)
    assert result.verified is False
    assert result.reason == "observation_stale"


def test_future_observation_is_refused():
    result = dv.validate_demo_status(_status(observed_at=NOW + 600), now=NOW)
    assert result.verified is False
    assert result.reason == "observation_stale"


@pytest.mark.parametrize(
    "schema", ["exness-demo/2", "", "mt5-live/1", None]
)
def test_unsupported_schema_is_refused(schema):
    result = dv.validate_demo_status(_status(schema_version=schema), now=NOW)
    assert result.verified is False
    assert result.reason == "unsupported_demo_schema"


def test_incomplete_account_binding_is_refused():
    payload = _status()
    payload["account"].pop("identity")
    result = dv.validate_demo_status(payload, now=NOW)
    assert result.verified is False
    assert result.reason == "account_binding_incomplete"


def test_non_numeric_login_is_refused():
    payload = _status()
    payload["account"]["login"] = "demo-account"
    result = dv.validate_demo_status(payload, now=NOW)
    assert result.verified is False


def test_invalid_gateway_identity_is_refused():
    result = dv.validate_demo_status(_status(gateway_id="short"), now=NOW)
    assert result.verified is False
    assert result.reason == "gateway_identity_invalid"


def test_verification_response_contains_no_secrets():
    payload = dv.validate_demo_status(_status(), now=NOW).to_dict()
    text = json.dumps(payload).lower()

    for forbidden in ("token", "secret", "password", "key_file"):
        assert forbidden not in text


# ── unconfigured Core ──────────────────────────────────────────────────────


def test_unconfigured_core_never_verifies(monkeypatch):
    monkeypatch.delenv(dv.CORE_DESK_URL_ENV, raising=False)
    monkeypatch.delenv(dv.CORE_DESK_TOKEN_ENV, raising=False)
    result = dv.verify_demo_account()

    assert result.verified is False
    assert result.reason == "core_desk_url_not_configured"


def test_short_core_token_is_refused(monkeypatch):
    monkeypatch.setenv(dv.CORE_DESK_URL_ENV, "http://127.0.0.1:9999")
    monkeypatch.setenv(dv.CORE_DESK_TOKEN_ENV, "short")
    result = dv.verify_demo_account()

    assert result.verified is False
    assert result.reason == "core_desk_token_not_configured"


def test_unreachable_core_is_not_verified(monkeypatch):
    import urllib.error

    monkeypatch.setenv(dv.CORE_DESK_URL_ENV, "http://127.0.0.1:9")
    monkeypatch.setenv(dv.CORE_DESK_TOKEN_ENV, "c" * 40)

    def unreachable(*_args, **_kwargs):
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr(dv.urllib.request, "urlopen", unreachable)
    result = dv.verify_demo_account()

    assert result.verified is False
    assert result.reason == "core_desk_unavailable:URLError"


# ── profile diagnostics ────────────────────────────────────────────────────


def test_profile_diagnostics_report_a_missing_file(monkeypatch, tmp_path):
    target = tmp_path / "exness-demo.json"
    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(target))
    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)

    status = dv.profile_status()

    assert status["configured"] is True
    assert status["exists"] is False
    assert status["eligible"] is False
    assert "profile_file_missing" in status["issues"]


def test_profile_diagnostics_report_an_unconfigured_profile(monkeypatch):
    monkeypatch.delenv(dv.DEMO_PROFILE_ENV, raising=False)
    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)

    status = dv.profile_status()

    assert status["configured"] is False
    assert status["issues"] == ["profile_path_not_configured"]


def test_profile_diagnostics_accept_a_complete_demo_profile(monkeypatch, tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text("d" * 64, encoding="ascii")
    key_file = tmp_path / "id_ed25519"
    key_file.write_text("not-a-real-key", encoding="ascii")
    known_hosts = tmp_path / "known_hosts"
    known_hosts.write_text("", encoding="ascii")

    profile = {
        "schema_version": "exness-demo/1",
        "endpoint": "http://127.0.0.1:8722",
        "token_file": str(token_file),
        "gateway_id": "e" * 64,
        "account": {
            "environment": "demo",
            "broker": "Exness",
            "server": "Exness-Demo",
            "login": "12345678",
            "identity": "exness:demo:12345678",
        },
        "ssh_peer": {
            "host": "vps.example.invalid",
            "user": "demo",
            "key_file": str(key_file),
            "known_hosts_file": str(known_hosts),
        },
    }
    target = tmp_path / "exness-demo.json"
    target.write_text(json.dumps(profile), encoding="utf-8")
    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(target))
    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)

    status = dv.profile_status()

    assert status["eligible"] is True
    assert status["issues"] == []
    assert status["gateway_id_present"] is True
    assert status["token_file_configured"] is True
    assert status["ssh_peer_configured"] is True
    # Never reports credential material.
    assert "ddddd" not in json.dumps(status)


def test_profile_diagnostics_are_host_independent(monkeypatch, tmp_path):
    """The same demo configuration under two directories reports identically."""
    account = {
        "environment": "demo",
        "broker": "Exness",
        "server": "Exness-Demo",
        "login": "12345678",
        "identity": "exness:demo:12345678",
    }

    def write_profile(directory, login="12345678"):
        directory.mkdir()
        token_file = directory / "token"
        token_file.write_text("d" * 64, encoding="ascii")
        key_file = directory / "key"
        key_file.write_text("not-a-real-key", encoding="ascii")
        target = directory / "exness-demo.json"
        target.write_text(
            json.dumps(
                {
                    "schema_version": "exness-demo/1",
                    "endpoint": "http://127.0.0.1:8722",
                    "token_file": str(token_file),
                    "gateway_id": "e" * 64,
                    "account": dict(account, login=login),
                    "ssh_peer": {
                        "host": "vps.example.invalid",
                        "user": "demo",
                        "key_file": str(key_file),
                        "known_hosts_file": str(key_file),
                    },
                }
            ),
            encoding="utf-8",
        )
        return target

    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)
    first_target = write_profile(tmp_path / "a")
    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(first_target))
    first = dv.profile_status()

    second_target = write_profile(tmp_path / "b")
    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(second_target))
    second = dv.profile_status()

    assert "profile_path" not in first
    assert str(tmp_path) not in json.dumps(first)
    assert len(first["profile_digest"]) == 64
    assert first["profile_digest"] == second["profile_digest"]

    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(write_profile(tmp_path / "c", login="87654321")))
    assert dv.profile_status()["profile_digest"] != first["profile_digest"]


def test_profile_diagnostics_refuse_a_live_account(monkeypatch, tmp_path):
    profile = {
        "schema_version": "exness-demo/1",
        "endpoint": "http://127.0.0.1:8722",
        "token_file": str(tmp_path / "token"),
        "gateway_id": "e" * 64,
        "account": {
            "environment": "live",
            "broker": "Exness",
            "server": "Exness-Real",
            "login": "12345678",
            "identity": "exness:live:12345678",
        },
        "ssh_peer": {"host": "vps", "user": "demo", "key_file": "C:/k", "known_hosts_file": "C:/h"},
    }
    target = tmp_path / "profile.json"
    target.write_text(json.dumps(profile), encoding="utf-8")
    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(target))
    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)

    status = dv.profile_status()

    assert status["eligible"] is False
    assert "account_not_demo" in status["issues"]


def test_profile_diagnostics_refuse_a_non_loopback_endpoint(monkeypatch, tmp_path):
    profile = {
        "schema_version": "exness-demo/1",
        "endpoint": "http://broker.example.invalid:8722",
        "token_file": "C:/token",
        "gateway_id": "e" * 64,
        "account": {
            "environment": "demo",
            "broker": "Exness",
            "server": "Exness-Demo",
            "login": "12345678",
            "identity": "exness:demo:12345678",
        },
        "ssh_peer": {"host": "vps", "user": "demo", "key_file": "C:/k", "known_hosts_file": "C:/h"},
    }
    target = tmp_path / "profile.json"
    target.write_text(json.dumps(profile), encoding="utf-8")
    monkeypatch.setenv(dv.DEMO_PROFILE_ENV, str(target))
    monkeypatch.delenv("NIBLIT_MT5_DEMO_PROFILE", raising=False)

    status = dv.profile_status()

    assert "endpoint_not_pinned_loopback" in status["issues"]

import io
import json
from pathlib import Path
import sys

import pytest

from cli import main
from explainer import explain_log, explain_offline
from log_parser import parse_log, parse_log_file, redact_secrets

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


class FakeResponse:
    def __init__(self, text: str):
        self.text = text


class FakeModels:
    def __init__(self, reply: str | None = None, error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.last_call = None

    def generate_content(self, model: str, contents: str):
        self.last_call = {"model": model, "contents": contents}
        if self.error is not None:
            raise self.error
        return FakeResponse(self.reply or "")


class FakeClient:
    def __init__(self, reply: str | None = None, error: Exception | None = None):
        self.models = FakeModels(reply=reply, error=error)


def test_redact_secrets_strips_urls_headers_env_json_and_tokens():
    raw = "\n".join(
        [
            "db=postgres://admin:TopSecret123@db.local:5432/app",
            "Authorization: Bearer abcDEF123456.xyz",
            '{"client_secret": "shh_value_99"}',
            "OPENAI_API_KEY=sk-proj-1234567890abcdef1234",
            "Token leaked: ghp_1234567890abcdefghij",
        ]
    )
    redacted, count = redact_secrets(raw)

    assert count == 5
    for secret in ("TopSecret123", "abcDEF123456", "shh_value_99", "sk-proj-", "ghp_"):
        assert secret not in redacted
    assert redacted.count("[REDACTED]") == 5


def test_parse_log_extracts_latest_traceback_and_metadata():
    raw = (
        "2026-12-18 10:00:00 WARN First issue\n"
        "Traceback (most recent call last):\n"
        '  File "old.py", line 5, in boot\n'
        "    int('x')\n"
        "ValueError: invalid literal\n"
        "2026-12-18 10:01:00 ERROR Second issue\n"
        "Traceback (most recent call last):\n"
        '  File "service.py", line 27, in normalize\n'
        "    return raw.strip()\n"
        "AttributeError: 'NoneType' object has no attribute 'strip'\n"
    )
    parsed = parse_log(raw)

    assert parsed.has_traceback is True
    assert parsed.error_type == "AttributeError"
    assert parsed.error_message == "'NoneType' object has no attribute 'strip'"
    assert parsed.file_path == "service.py"
    assert parsed.line_number == 27
    assert parsed.function_name == "normalize"
    assert len(parsed.frames) == 1
    assert parsed.severity_counts == {"CRITICAL": 0, "ERROR": 1, "WARNING": 1}


def test_parse_log_handles_plain_server_log_without_traceback():
    parsed = parse_log_file(SAMPLES_DIR / "server_error.log")

    assert parsed.has_traceback is False
    assert parsed.error_type == "LogError"
    assert "Database pool exhausted" in parsed.error_message
    assert parsed.file_path is None
    assert parsed.redaction_count == 1
    assert "demo_secret_value" not in parsed.excerpt
    assert parsed.severity_counts == {"CRITICAL": 1, "ERROR": 1, "WARNING": 1}


def test_parse_log_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        parse_log("   \n\t  ")


def test_parse_sample_api_crash_log_redacts_all_three_secrets():
    parsed = parse_log_file(SAMPLES_DIR / "api_crash.log")

    assert parsed.redaction_count == 3
    assert parsed.error_type == "KeyError"
    assert parsed.error_message == "'profile'"
    assert parsed.line_number == 42
    assert parsed.function_name == "fetch_user"
    assert len(parsed.frames) == 2
    for leaked in ("SuperSecret99", "AIzaSyDemoFakeKey", "demoPayload"):
        assert leaked not in parsed.excerpt


def test_explain_log_with_mocked_gemini_fenced_json():
    raw = (
        "Traceback (most recent call last):\n"
        '  File "db.py", line 12, in connect\n'
        "    open_conn()\n"
        "ConnectionRefusedError: postgres://admin:LeakMe123@db:5432/app\n"
    )
    parsed = parse_log(raw)
    reply = (
        "```json\n"
        '{"summary": "Database connection refused.", '
        '"root_cause": "PostgreSQL is not reachable on port 5432.", '
        '"suggested_fix": "Start the database container and check the host/port.", '
        '"confidence": "HIGH"}\n'
        "```"
    )
    fake = FakeClient(reply=reply)
    diagnosis = explain_log(parsed, model="gemini-3.5-flash-lite", client=fake)

    assert diagnosis.source == "gemini"
    assert diagnosis.model == "gemini-3.5-flash-lite"
    assert diagnosis.confidence == "high"
    assert diagnosis.summary == "Database connection refused."
    assert "LeakMe123" not in fake.models.last_call["contents"]


def test_explain_log_normalizes_invalid_confidence_and_handles_missing_key(monkeypatch):
    parsed = parse_log_file(SAMPLES_DIR / "api_crash.log")
    fake = FakeClient(
        reply=(
            '{"summary": "Missing profile key.", '
            '"root_cause": "Response omitted profile.", '
            '"suggested_fix": "Use payload.get(\'profile\').", '
            '"confidence": "certain"}'
        )
    )
    diagnosis = explain_log(parsed, client=fake)
    assert diagnosis.confidence == "medium"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    offline_diag = explain_log(parsed, allow_fallback=True)
    assert offline_diag.source == "offline"
    assert "GEMINI_API_KEY" in (offline_diag.note or "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        explain_log(parsed, allow_fallback=False)


def test_explain_log_falls_back_or_raises_on_model_errors():
    parsed = parse_log_file(SAMPLES_DIR / "api_crash.log")

    bad_json_client = FakeClient(reply="not valid json at all")
    fallback = explain_log(parsed, client=bad_json_client, allow_fallback=True)
    assert fallback.source == "offline-fallback"
    assert fallback.confidence == "high"
    assert "offline" in (fallback.note or "").lower()

    with pytest.raises(ValueError, match="JSON"):
        explain_log(parsed, client=bad_json_client, allow_fallback=False)

    failing_client = FakeClient(error=RuntimeError("503 unavailable"))
    err_fallback = explain_log(
        parsed, client=failing_client, allow_fallback=True)
    assert err_fallback.source == "offline-fallback"
    assert "503 unavailable" in (err_fallback.note or "")


def test_explain_offline_unknown_error_uses_low_confidence():
    raw = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 9, in run\n'
        "    explode()\n"
        "CustomWeirdError: boom\n"
    )
    parsed = parse_log(raw)
    diagnosis = explain_offline(parsed)

    assert diagnosis.source == "offline"
    assert diagnosis.confidence == "low"
    assert "CustomWeirdError" in diagnosis.summary


def test_cli_json_and_text_modes_on_sample_file(capsys):
    sample = str(SAMPLES_DIR / "api_crash.log")

    exit_json = main([sample, "--offline", "--json"])
    assert exit_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["parsed"]["error_type"] == "KeyError"
    assert payload["parsed"]["redaction_count"] == 3
    assert payload["diagnosis"]["source"] == "offline"

    exit_text = main([sample, "--offline"])
    assert exit_text == 0
    out = capsys.readouterr().out
    assert "=== Py-Log-Doctor Diagnosis ===" in out
    assert "Redacted:   3 secret(s)" in out


def test_cli_reads_from_stdin_and_maps_errors(monkeypatch, capsys, tmp_path):
    zero_div = (
        "Traceback (most recent call last):\n"
        '  File "calc.py", line 8, in ratio\n'
        "    return a / b\n"
        "ZeroDivisionError: division by zero\n"
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(zero_div))
    assert main(["-", "--offline", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["parsed"]["error_type"] == "ZeroDivisionError"

    assert main([str(tmp_path / "missing.log"), "--offline"]) == 1
    assert "not found" in capsys.readouterr().err.lower()

    sample = str(SAMPLES_DIR / "api_crash.log")
    assert main([sample, "--offline", "--max-chars", "10"]) == 1
    assert "--max-chars" in capsys.readouterr().err

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert main([sample, "--no-fallback"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err

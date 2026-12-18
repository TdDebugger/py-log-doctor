from dataclasses import asdict, dataclass
import json
import os
import re

from google import genai

from log_parser import ParsedLog

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

_OFFLINE_RULES: dict[str, tuple[str, str, str]] = {
    "KeyError": (
        "Code tried to read a dictionary key that does not exist in the mapping.",
        "Use dict.get(key, default) or check `if key in data:` before indexing, and verify the upstream payload schema.",
        "high",
    ),
    "AttributeError": (
        "Code accessed an attribute or method that does not exist on that object (often because the value is None).",
        "Guard against None before attribute access (`if obj is not None:`) and inspect the object's actual type where the error fires.",
        "high",
    ),
    "IndexError": (
        "Code tried to access a list, tuple, or string index outside its valid range.",
        "Check `len(items)` or iterate directly over the sequence instead of assuming a fixed index exists.",
        "high",
    ),
    "TypeError": (
        "An operation or function received a value of an unexpected type, or the wrong number of arguments.",
        "Inspect argument types and counts at the failing call site, and validate/convert inputs before calling the function.",
        "medium",
    ),
    "ValueError": (
        "A function received an argument of the right type but an invalid value (such as bad parsing input).",
        "Validate input format and bounds before conversion or processing, and handle malformed input explicitly.",
        "medium",
    ),
    "ZeroDivisionError": (
        "An arithmetic division or modulo operation used a denominator of zero.",
        "Guard the calculation with `if denominator == 0:` and return a safe default or raise a clear validation error.",
        "high",
    ),
    "FileNotFoundError": (
        "The program tried to open a file path that does not exist relative to the current working directory.",
        "Resolve paths with `pathlib.Path(__file__).resolve().parent` or verify `path.exists()` before opening.",
        "high",
    ),
    "ModuleNotFoundError": (
        "Python could not locate an imported package in the active environment.",
        "Activate the right virtual environment and install the missing dependency with `pip install <package>`.",
        "high",
    ),
    "ImportError": (
        "A module was found, but importing a specific symbol failed (often a circular import or version mismatch).",
        "Check the exported symbol name, package version compatibility, and whether two files import each other at top level.",
        "medium",
    ),
    "ConnectionRefusedError": (
        "The target host or local port refused the network connection (service is down or listening elsewhere).",
        "Confirm the target service is running, verify host/port settings, and check firewall or container port mappings.",
        "high",
    ),
    "TimeoutError": (
        "A network or I/O call exceeded its timeout window without completing.",
        "Check upstream latency/availability, add explicit retries with backoff, and inspect slow queries or locks.",
        "medium",
    ),
    "PermissionError": (
        "The process lacks filesystem or OS permissions to read, write, or execute the target path.",
        "Check file ownership/permissions, ensure the file is not locked by another process, and avoid writing to protected directories.",
        "high",
    ),
    "NameError": (
        "Code referenced a variable or function name that has not been defined in the current scope.",
        "Fix typos, check variable initialization order, or add the missing import/definition.",
        "high",
    ),
    "SyntaxError": (
        "Python failed to parse the source file due to invalid syntax such as a missing bracket, colon, or quote.",
        "Inspect the reported line and the line immediately above it for unclosed delimiters or indentation mistakes.",
        "high",
    ),
    "RuntimeError": (
        "An error occurred during execution that did not match a more specific built-in exception type.",
        "Inspect the failing function and error message to trace the invalid state transition or configuration issue.",
        "medium",
    ),
}

_VALID_CONFIDENCE = {"high", "medium", "low"}


@dataclass
class Diagnosis:
    summary: str
    root_cause: str
    suggested_fix: str
    confidence: str
    source: str
    model: str | None = None
    note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def build_prompt(parsed: ParsedLog) -> str:
    """Build a concise debugging prompt from an already-redacted ParsedLog."""
    location = (
        f"{parsed.file_path}:{parsed.line_number} in {parsed.function_name}"
        if parsed.file_path
        else "No Python traceback frame found"
    )
    return (
        "You are a senior Python debugging assistant.\n"
        "Analyze the sanitized error summary below and respond with ONLY a valid JSON object "
        "using exactly these keys:\n"
        '- "summary": 1 concise sentence naming what failed\n'
        '- "root_cause": 1-2 sentences explaining the most likely technical cause\n'
        '- "suggested_fix": concrete, actionable fix steps\n'
        '- "confidence": one of "high", "medium", or "low"\n\n'
        "Rules:\n"
        "- Do not wrap output in markdown fences or extra prose.\n"
        "- Never invent secret values or ask the user to disable security checks.\n\n"
        f"Error Type: {parsed.error_type}\n"
        f"Error Message: {parsed.error_message}\n"
        f"Location: {location}\n"
        f"Severity Counts: {json.dumps(parsed.severity_counts)}\n\n"
        f"Sanitized Log Excerpt:\n{parsed.excerpt}\n"
    )


def _extract_json_object(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()

    try:
        loaded = json.loads(text)
        if isinstance(loaded, dict):
            return loaded
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            loaded = json.loads(text[start: end + 1])
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            return None
    return None


def explain_offline(
    parsed: ParsedLog,
    *,
    source: str = "offline",
    note: str | None = None,
) -> Diagnosis:
    """Return a deterministic rule-based diagnosis without any network calls."""
    short_type = parsed.error_type.rsplit(".", 1)[-1]
    rule = _OFFLINE_RULES.get(
        parsed.error_type) or _OFFLINE_RULES.get(short_type)

    location_hint = (
        f" at {parsed.file_path}:{parsed.line_number} ({parsed.function_name})"
        if parsed.file_path
        else ""
    )
    msg_suffix = f": {parsed.error_message}" if parsed.error_message else ""
    summary = f"{parsed.error_type}{msg_suffix}{location_hint}."

    if rule:
        root_cause, suggested_fix, confidence = rule
        if short_type == "KeyError" and parsed.error_message:
            root_cause = f"Code tried to look up missing dictionary key {parsed.error_message}."
    else:
        root_cause = (
            "The log reported an error that does not match a built-in offline exception rule."
        )
        suggested_fix = (
            "Inspect the final error line and surrounding stack frames, reproduce locally with minimal input, "
            "or run with GEMINI_API_KEY set for deeper analysis."
        )
        confidence = "low"

    return Diagnosis(
        summary=summary,
        root_cause=root_cause,
        suggested_fix=suggested_fix,
        confidence=confidence,
        source=source,
        model=None,
        note=note,
    )


def explain_log(
    parsed: ParsedLog,
    *,
    model: str | None = None,
    client: genai.Client | None = None,
    offline: bool = False,
    allow_fallback: bool = True,
) -> Diagnosis:
    """Diagnose a ParsedLog with Gemini or fall back to offline exception rules."""
    if offline:
        return explain_offline(
            parsed,
            source="offline",
            note="Offline mode enabled (--offline).",
        )

    if client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            if allow_fallback:
                return explain_offline(
                    parsed,
                    source="offline",
                    note="GEMINI_API_KEY not set; used offline rule-based diagnosis.",
                )
            raise RuntimeError("Set GEMINI_API_KEY or run with --offline.")
        client = genai.Client(api_key=api_key)

    target_model = model or DEFAULT_MODEL
    prompt = build_prompt(parsed)

    try:
        response = client.models.generate_content(
            model=target_model,
            contents=prompt,
        )
        raw_text = (response.text or "").strip()
        if not raw_text:
            raise ValueError("Model returned an empty response.")

        payload = _extract_json_object(raw_text)
        if not payload:
            raise ValueError("Model response was not valid JSON.")

        summary = str(payload.get("summary", "")).strip()
        root_cause = str(payload.get("root_cause", "")).strip()
        suggested_fix = str(payload.get("suggested_fix", "")).strip()
        confidence = str(payload.get("confidence", "medium")).strip().lower()

        if not (summary and root_cause and suggested_fix):
            raise ValueError("Model JSON missed required diagnosis fields.")
        if confidence not in _VALID_CONFIDENCE:
            confidence = "medium"

        return Diagnosis(
            summary=summary,
            root_cause=root_cause,
            suggested_fix=suggested_fix,
            confidence=confidence,
            source="gemini",
            model=target_model,
        )
    except Exception as exc:
        if not allow_fallback:
            raise
        return explain_offline(
            parsed,
            source="offline-fallback",
            note=f"Gemini request failed ({exc}); used offline rule-based diagnosis.",
        )

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys

MAX_EXCERPT_CHARS = 4000

_SECRET_KEY_NAMES = (
    r"(?:api[_-]?key|secret|password|passwd|access[_-]?token|"
    r"auth[_-]?token|client[_-]?secret|token)"
)

# Order matters: more specific URI/header/assignment rules run before bare key prefixes.
_REDACTION_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s/@]*):"
            r"(?!\[REDACTED\])([^@\s/]+)(@)",
            flags=re.IGNORECASE,
        ),
        r"\1:[REDACTED]\3",
    ),
    (
        re.compile(
            r"(?i)\b(Bearer\s+)(?!\[REDACTED\])([A-Za-z0-9._\-+/=]{8,})"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            rf'(?i)(["\']?)\b([a-z0-9_]*{_SECRET_KEY_NAMES})\1\s*:\s*'
            r'(["\'])(?!\[REDACTED\])((?:(?!\3)[^\r\n])+)\3'
        ),
        r"\1\2\1: \3[REDACTED]\3",
    ),
    (
        re.compile(
            rf'(?i)\b([a-z0-9_]*{_SECRET_KEY_NAMES})\s*=\s*'
            r'(["\']?)(?!\[REDACTED\])([^\s"\',;}}\]]+)\2'
        ),
        r"\1=\2[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?i)\b([a-z0-9_]*(?:api[_-]?key|password|passwd|secret|"
            r"access[_-]?token|auth[_-]?token|client[_-]?secret))\s*:\s*"
            r'(?!\[REDACTED\])([^\s"\',;}\]]{6,})'
        ),
        r"\1: [REDACTED]",
    ),
    (
        re.compile(
            r"(?:AIza[0-9A-Za-z\-_]{20,}|"
            r"sk-(?:proj-)?[0-9A-Za-z\-_]{16,}|"
            r"gh[pousr]_[0-9A-Za-z]{20,}|"
            r"github_pat_[0-9A-Za-z_]{20,}|"
            r"AKIA[0-9A-Z]{16})"
        ),
        "[REDACTED]",
    ),
)

_FRAME_PATTERN = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')
_EXCEPTION_PATTERN = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)(?::\s*(.*))?$")
_SEVERITY_PATTERN = re.compile(r"\b(CRITICAL|FATAL|ERROR|WARNING|WARN)\b")
_ERROR_LINE_PATTERN = re.compile(r"\b(CRITICAL|FATAL|ERROR)\b")


@dataclass
class StackFrame:
    file_path: str
    line_number: int
    function_name: str


@dataclass
class ParsedLog:
    error_type: str
    error_message: str
    file_path: str | None
    line_number: int | None
    function_name: str | None
    frames: list[StackFrame]
    excerpt: str
    redaction_count: int
    has_traceback: bool
    severity_counts: dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)


def redact_secrets(text: str) -> tuple[str, int]:
    """Replace credentials, tokens, and API keys with [REDACTED] and count hits."""
    redacted = text
    total_hits = 0

    for pattern, replacement in _REDACTION_RULES:
        redacted, hits = pattern.subn(replacement, redacted)
        total_hits += hits

    return redacted, total_hits


def _count_severities(lines: list[str]) -> dict[str, int]:
    counts = {"CRITICAL": 0, "ERROR": 0, "WARNING": 0}
    for line in lines:
        match = _SEVERITY_PATTERN.search(line)
        if not match:
            continue
        level = match.group(1)
        if level == "WARN":
            counts["WARNING"] += 1
        elif level == "FATAL":
            counts["CRITICAL"] += 1
        else:
            counts[level] += 1
    return counts


def parse_log(raw_text: str, max_excerpt_chars: int = MAX_EXCERPT_CHARS) -> ParsedLog:
    """Redact secrets and extract the latest Python traceback or error summary."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Log content cannot be empty.")

    # Redact before parsing so messages, frames, and excerpts stay sanitized.
    sanitized_text, redaction_count = redact_secrets(raw_text)
    lines = sanitized_text.splitlines()
    severity_counts = _count_severities(lines)

    traceback_indices = [
        idx
        for idx, line in enumerate(lines)
        if "Traceback (most recent call last):" in line
    ]

    if traceback_indices:
        start_idx = traceback_indices[-1]
        end_idx = start_idx
        frames: list[StackFrame] = []
        error_type = "TracebackError"
        error_message = ""

        for idx in range(start_idx + 1, len(lines)):
            line = lines[idx]
            frame_match = _FRAME_PATTERN.match(line)
            if frame_match:
                frames.append(
                    StackFrame(
                        file_path=frame_match.group(1),
                        line_number=int(frame_match.group(2)),
                        function_name=frame_match.group(3).strip(),
                    )
                )
                end_idx = idx
                continue

            if not line.strip():
                continue

            if frames and not line[0].isspace():
                stripped = line.strip()
                exc_match = _EXCEPTION_PATTERN.match(stripped)
                if exc_match and (
                    ":" in stripped
                    or exc_match.group(1).endswith(
                        ("Error", "Exception", "Warning", "Exit", "Interrupt", "Iteration")
                    )
                ):
                    error_type = exc_match.group(1)
                    error_message = (exc_match.group(2) or "").strip()
                else:
                    error_type = "UnknownError"
                    error_message = stripped
                end_idx = idx
                break

            end_idx = idx

        excerpt = "\n".join(lines[start_idx : end_idx + 1])
        if len(excerpt) > max_excerpt_chars:
            excerpt = excerpt[-max_excerpt_chars:]

        top_frame = frames[-1] if frames else None
        return ParsedLog(
            error_type=error_type,
            error_message=error_message,
            file_path=top_frame.file_path if top_frame else None,
            line_number=top_frame.line_number if top_frame else None,
            function_name=top_frame.function_name if top_frame else None,
            frames=frames,
            excerpt=excerpt,
            redaction_count=redaction_count,
            has_traceback=True,
            severity_counts=severity_counts,
        )

    # Fallback for plain server logs without a Python traceback.
    error_lines = [line.strip() for line in lines if _ERROR_LINE_PATTERN.search(line)]
    non_empty = [line.strip() for line in lines if line.strip()]
    error_message = error_lines[-1] if error_lines else non_empty[-1]
    error_type = "LogError" if error_lines else "UnknownError"

    excerpt = "\n".join(lines[-25:])
    if len(excerpt) > max_excerpt_chars:
        excerpt = excerpt[-max_excerpt_chars:]

    return ParsedLog(
        error_type=error_type,
        error_message=error_message,
        file_path=None,
        line_number=None,
        function_name=None,
        frames=[],
        excerpt=excerpt,
        redaction_count=redaction_count,
        has_traceback=False,
        severity_counts=severity_counts,
    )


def parse_log_file(path: str | Path, max_excerpt_chars: int = MAX_EXCERPT_CHARS) -> ParsedLog:
    """Read a log file from disk and return its parsed, redacted summary."""
    target = Path(path)
    content = target.read_text(encoding="utf-8", errors="replace")
    return parse_log(content, max_excerpt_chars=max_excerpt_chars)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python log_parser.py <path-to-log-file>")
        sys.exit(1)

    parsed = parse_log_file(sys.argv[1])
    print(json.dumps(parsed.to_dict(), indent=2))
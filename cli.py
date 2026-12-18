import argparse
import json
import sys

from explainer import DEFAULT_MODEL, Diagnosis, explain_log
from log_parser import MAX_EXCERPT_CHARS, ParsedLog, parse_log, parse_log_file


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="py-log-doctor",
        description="Redact secrets, parse Python tracebacks, and explain crash logs.",
    )
    parser.add_argument(
        "log_file",
        nargs="?",
        default=None,
        help="Path to a log file, or '-' to read from stdin.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON containing parsed metadata and diagnosis.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip Gemini API calls and use built-in offline exception rules.",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Exit non-zero instead of falling back when GEMINI_API_KEY is missing or the API fails.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model to use (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=MAX_EXCERPT_CHARS,
        help=f"Maximum sanitized log excerpt length (default: {MAX_EXCERPT_CHARS}).",
    )
    return parser


def format_report(parsed: ParsedLog, diagnosis: Diagnosis) -> str:
    """Format parsed log details and diagnosis for terminal display."""
    location = (
        f"{parsed.file_path}:{parsed.line_number} in {parsed.function_name}"
        if parsed.file_path
        else "(no Python traceback frame found)"
    )
    error_line = (
        f"{parsed.error_type}: {parsed.error_message}"
        if parsed.error_message
        else parsed.error_type
    )
    counts = parsed.severity_counts
    source_line = (
        f"{diagnosis.source} ({diagnosis.model}, {diagnosis.confidence} confidence)"
        if diagnosis.model
        else f"{diagnosis.source} ({diagnosis.confidence} confidence)"
    )

    lines = [
        "=== Py-Log-Doctor Diagnosis ===",
        f"Error:      {error_line}",
        f"Location:   {location}",
        f"Severities: CRITICAL={counts['CRITICAL']} ERROR={counts['ERROR']} WARNING={counts['WARNING']}",
        f"Redacted:   {parsed.redaction_count} secret(s) stripped before analysis",
        "",
        "Summary:",
        f"  {diagnosis.summary}",
        "",
        "Root Cause:",
        f"  {diagnosis.root_cause}",
        "",
        "Suggested Fix:",
        f"  {diagnosis.suggested_fix}",
        "",
        f"Source:     {source_line}",
    ]
    if diagnosis.note:
        lines.append(f"Note:       {diagnosis.note}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.max_chars < 100:
            raise ValueError("--max-chars must be at least 100.")

        if args.log_file == "-" or (args.log_file is None and not sys.stdin.isatty()):
            raw_text = sys.stdin.read()
            parsed = parse_log(raw_text, max_excerpt_chars=args.max_chars)
        elif args.log_file is None:
            parser.print_usage(sys.stderr)
            print("Provide a log file path or pipe log text into stdin.",
                  file=sys.stderr)
            return 2
        else:
            parsed = parse_log_file(
                args.log_file, max_excerpt_chars=args.max_chars)

        diagnosis = explain_log(
            parsed,
            model=args.model,
            offline=args.offline,
            allow_fallback=not args.no_fallback,
        )
    except FileNotFoundError as exc:
        print(f"Error: Log file not found ({exc.filename}).", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        output = {
            "parsed": parsed.to_dict(),
            "diagnosis": diagnosis.to_dict(),
        }
        print(json.dumps(output, indent=2))
    else:
        print(format_report(parsed, diagnosis))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

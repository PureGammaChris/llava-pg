"""Queue review of extracted fields and produce a separate release receipt."""

import argparse
from pathlib import Path

from .review import make_queue, publish_json, read_json, resolve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("queue", "second-read", "resolve"):
        command = commands.add_parser(name)
        command.add_argument("--report", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    queue = commands.choices["queue"]
    queue.add_argument("--include-agreed", action="store_true", help="list all extracted fields")
    queue.add_argument("--second-read", type=Path, action="append", dest="readings",
                       help="replay a saved second read with its response, repeat once per page")
    second = commands.choices["second-read"]
    second.add_argument("--source", required=True, type=Path, help="original PDF or the selected page's source image")
    second.add_argument("--page", required=True, type=int, help="one-based page in the extraction report")
    second.add_argument("--port", type=int, default=8001, help="local DeepSeek V4.1 Flash 1214 service port")
    second.add_argument("--include-response", action="store_true",
                        help="retain the exact validated response for offline replay in a queue")
    resolution = commands.choices["resolve"]
    resolution.add_argument("--decisions", required=True, type=Path)
    resolution.add_argument("--require-reviewed", action="store_true", help="require a decision on every field")
    args = parser.parse_args(argv)
    try:
        report, digest = read_json(args.report)
        if args.command == "queue":
            result = make_queue(report, digest, include_agreed=args.include_agreed)
            if args.readings:
                from .second_read import replay_readings

                result["second_reads"] = replay_readings(report, digest, args.readings)
        elif args.command == "second-read":
            from .second_read import second_read

            if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
                raise ValueError("supply a new output path in an existing directory")
            result = second_read(report, digest, source=args.source, page=args.page, port=args.port,
                                 include_response=args.include_response)
        else:
            decisions, decisions_digest = read_json(args.decisions)
            result = resolve(report, digest, decisions, decisions_digest, require_reviewed=args.require_reviewed)
        publish_json(args.output, result)
    except (ImportError, OSError, TypeError, ValueError) as error:
        parser.exit(2, f"pg_document_review: {error}\n")
    return int(result.get("status") == "incomplete")


if __name__ == "__main__":
    raise SystemExit(main())

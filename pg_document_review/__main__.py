"""Queue review of extracted fields and produce a separate release receipt."""

import argparse
from pathlib import Path

from .review import make_queue, publish_json, read_json, resolve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("queue", "resolve"):
        command = commands.add_parser(name)
        command.add_argument("--report", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    queue = commands.choices["queue"]
    queue.add_argument("--include-agreed", action="store_true", help="list all extracted fields")
    resolution = commands.choices["resolve"]
    resolution.add_argument("--decisions", required=True, type=Path)
    resolution.add_argument("--require-reviewed", action="store_true", help="require a decision on every field")
    args = parser.parse_args(argv)
    try:
        report, digest = read_json(args.report)
        if args.command == "queue":
            result = make_queue(report, digest, include_agreed=args.include_agreed)
        else:
            decisions, decisions_digest = read_json(args.decisions)
            result = resolve(report, digest, decisions, decisions_digest, require_reviewed=args.require_reviewed)
        publish_json(args.output, result)
    except (OSError, TypeError, ValueError) as error:
        parser.exit(2, f"pg_document_review: {error}\n")
    return int(result.get("status") == "incomplete")


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .contract import MAX_RESPONSE_CHARS, parse, prompt, score
from .intake import Limits, prepare


def read_text(path: Path) -> str:
    with path.open(encoding="utf-8") as handle:
        return handle.read(MAX_RESPONSE_CHARS + 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local scanned pages and verify extraction output.")
    commands = parser.add_subparsers(dest="command", required=True)
    intake = commands.add_parser("prepare")
    intake.add_argument("source", type=Path)
    intake.add_argument("destination", type=Path)
    for option, value in vars(Limits()).items():
        intake.add_argument("--" + option.replace("_", "-"), type=int, default=value)
    for name in ("prompt", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--page", type=int, required=True)
        command.add_argument("--field", action="append", required=True, dest="fields")
        if name == "validate":
            command.add_argument("response", type=Path)
            command.add_argument("--reference", type=Path)
    options = parser.parse_args()
    try:
        if options.command == "prepare":
            limits = Limits(**{name: getattr(options, name) for name in vars(Limits())})
            result = prepare(options.source, options.destination, limits)
        elif options.command == "prompt":
            print(prompt(options.fields, options.page))
            return
        else:
            answer = parse(read_text(options.response), options.fields, options.page)
            result = {"schema_valid": True}
            if options.reference:
                reference = parse(read_text(options.reference), options.fields, options.page)
                result["score"] = score(answer, reference)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    except Exception as exc:
        parser.exit(2, f"pg_documents: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()

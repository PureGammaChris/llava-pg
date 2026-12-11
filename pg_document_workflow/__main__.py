"""Extract a PDF or ordered image pages with a local LLaVA checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pg_documents.intake import Limits

from .contract import ExtractionSpec
from .merge import MAX_PLAN_BYTES, TableJoin, parse_table_plan
from .workflow import extract_document, write_report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="generate and reconcile a document report")
    input_kind = extract.add_mutually_exclusive_group(required=True)
    input_kind.add_argument("--pdf", type=Path, help="one local PDF in page order")
    input_kind.add_argument("--image", type=Path, action="append", help="a local PNG or JPEG, repeat in page order")
    extract.add_argument("--model", type=Path, required=True, help="local Transformers checkpoint directory")
    extract.add_argument("--revision", help="optional immutable checkpoint revision for the run record")
    extract.add_argument("--device", default="cpu", help="cpu, npu:<index>, or cuda:<index>")
    extract.add_argument("--precision", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    extract.add_argument("--field", action="append", default=[], help="requested field key, repeatable")
    extract.add_argument("--tables", action="store_true", help="request visible table fragments")
    extract.add_argument("--table-plan", type=Path, help="optional operator-declared cross-page table joins")
    extract.add_argument("--max-new-tokens", type=int, default=192, help="generation limit per page")
    extract.add_argument("--dpi", type=int, default=144, help="PDF render DPI")
    extract.add_argument("--max-pages", type=int, default=12)
    extract.add_argument("--max-megapixels", type=int, default=8, help="per-page decoded pixel limit")
    extract.add_argument("--total-megapixels", type=int, default=32, help="total decoded pixel limit")
    extract.add_argument("--max-mib", type=int, default=32, help="combined input size limit")
    extract.add_argument("--include-raw", action="store_true", help="include bounded raw model text in the sensitive report")
    extract.add_argument("--allow-json-fence", action="store_true", help="permit one full JSON-labelled Markdown fence")
    extract.add_argument("--output", type=Path, required=True, help="new JSON file")
    return parser


def _private_plan(path: Path) -> tuple[TableJoin, ...]:
    if not path.is_file():
        raise ValueError("table plan must be a local regular file")
    with path.open("rb") as input_file:
        return parse_table_plan(input_file.read(MAX_PLAN_BYTES + 1))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if not args.model.is_dir():
            raise ValueError("--model must be a local checkpoint directory")
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("output already exists")
        if not args.output.parent.is_dir():
            raise ValueError("output parent must be an existing directory")
        spec = ExtractionSpec(
            fields=tuple(args.field), tables=args.tables, max_new_tokens=args.max_new_tokens,
            include_raw=args.include_raw, allow_json_fence=args.allow_json_fence,
        )
        limits = Limits(
            dpi=args.dpi, max_pages=args.max_pages, max_megapixels=args.max_megapixels,
            total_megapixels=args.total_megapixels, max_mib=args.max_mib,
        )
        joins = _private_plan(args.table_plan) if args.table_plan else ()

        def load_backend():
            from pg_llava import LlavaRuntime, RuntimeConfig

            return LlavaRuntime.load(RuntimeConfig(
                str(args.model), device=args.device, precision=args.precision, offline=True, revision=args.revision,
            ))

        report = extract_document(
            load_backend, spec=spec, pdf=args.pdf, images=args.image or (), limits=limits, table_joins=joins,
        )
        write_report(args.output, report)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"pg-document-workflow: {exc}", file=sys.stderr)
        return 2

    print(json.dumps({"status": report["status"], **report["summary"]}, ensure_ascii=False))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())

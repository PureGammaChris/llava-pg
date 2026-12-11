"""Run a bounded local document extraction and retain per-page evidence."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from pg_documents.contract import MAX_RESPONSE_CHARS
from pg_documents.intake import Limits, PixelBudget, prepare

from .contract import ExtractionSpec, parse_page, response_payload, section_error
from .merge import TableJoin, merge_fields, merge_tables, validate_table_joins


class Generation(Protocol):
    text: str
    input_tokens: int
    output_tokens: int


class Backend(Protocol):
    metadata: dict[str, Any]

    def generate(self, prompt: str, *, images: Sequence[Path], max_new_tokens: int) -> Generation: ...


@dataclass(frozen=True)
class StagedPage:
    number: int
    image: Path
    source: dict[str, Any]
    raster: dict[str, Any]


def _stage_inputs(
    root: Path, pdf: Path | None, images: Sequence[Path], limits: Limits,
) -> tuple[list[StagedPage], list[dict[str, Any]]]:
    from PIL import Image

    sources = [Path(pdf)] if pdf is not None else [Path(image) for image in images]
    if not 1 <= len(sources) <= limits.max_pages:
        raise ValueError("source count is outside the document page budget")
    expected_types = {"application/pdf"} if pdf is not None else {"image/png", "image/jpeg"}
    budget = PixelBudget(limits)
    page_records, renderers = [], []
    inputs = []
    total_input_bytes = 0
    bytes_per_mib = 1024 * 1024

    def identity(details: os.stat_result) -> tuple[int, int, int, int]:
        return details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns

    # Validate input types and the combined byte budget before rasterizing any source.
    for index, source in enumerate(sources, 1):
        if not source.is_file():
            raise ValueError(f"source {index} must be a local regular file")
        before = source.stat()
        total_input_bytes += before.st_size
        if total_input_bytes > limits.max_mib * bytes_per_mib:
            raise ValueError("input sources exceed the combined byte budget")
        with source.open("rb") as header:
            magic = header.read(8)
        expected_header = magic.startswith(b"%PDF-") if pdf is not None else (
            magic.startswith(b"\x89PNG\r\n\x1a\n") or magic.startswith(b"\xff\xd8\xff")
        )
        if not expected_header:
            raise ValueError(f"source {index} does not have the requested PDF or raster input type")
        inputs.append((index, source, before))

    for index, source, before in inputs:
        if identity(before) != identity(source.stat()):
            raise ValueError(f"source {index} changed before preparation")
        output = root / f"source-{index:04d}"
        source_mib = (before.st_size + bytes_per_mib - 1) // bytes_per_mib
        local_limits = replace(limits, max_mib=source_mib, max_pages=limits.max_pages if pdf is not None else 1)
        try:
            manifest = prepare(source, output, local_limits)
        except (ValueError, RuntimeError, OSError, ImportError,
                Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ValueError(f"source {index} could not be prepared: {exc}") from exc
        if identity(before) != identity(source.stat()):
            raise ValueError(f"source {index} changed while being prepared")
        origin = manifest["source"]
        if origin["media_type"] not in expected_types:
            raise ValueError(f"source {index} does not have the requested PDF or raster input type")
        renderers.append({"source": index, **manifest["renderer"]})
        for entry in manifest["pages"]:
            budget.add(entry["width"], entry["height"])
            page_records.append(StagedPage(
                number=len(page_records) + 1,
                image=output / entry["image"],
                source={"index": index, "page": entry["page"], **origin},
                raster={key: entry[key] for key in ("sha256", "rgb_sha256", "width", "height")},
            ))

    return page_records, renderers


def _metadata(backend: Backend) -> dict[str, Any]:
    meta = getattr(backend, "metadata", None)
    if not isinstance(meta, dict):
        return {}
    result = {key: meta[key] for key in (
        "device", "dtype", "torch", "torch_npu", "transformers", "revision", "model_type", "attention",
    ) if key in meta and (isinstance(meta[key], str) or meta[key] is None)}
    if isinstance(meta.get("checkpoint"), str):
        result["checkpoint_name"] = Path(meta["checkpoint"]).name
    return result


def _page_record(page: StagedPage, spec: ExtractionSpec, backend: Backend) -> dict[str, Any]:
    prompt = spec.prompt(page.number)
    inference: dict[str, Any] = {
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    try:
        generated = backend.generate(prompt, images=[page.image], max_new_tokens=spec.max_new_tokens)
    except (RuntimeError, OSError, ValueError, ImportError):
        # Exception messages can contain local paths, document text, or backend details.
        inference.update(status="error", code="inference_failed")
        sections = {name: section_error("inference_failed") for name in spec.sections}
    else:
        inference["status"] = "ok"
        for name in ("input_tokens", "output_tokens"):
            count = getattr(generated, name, None)
            if type(count) is int and count >= 0:
                inference[name] = count
        if "output_tokens" in inference:
            inference["reached_token_limit"] = inference["output_tokens"] >= spec.max_new_tokens
        text = getattr(generated, "text", None)
        payload, inference["response_transport"] = response_payload(text, allow_json_fence=spec.allow_json_fence)
        if inference.get("reached_token_limit"):
            sections = {name: section_error("generation_truncated") for name in spec.sections}
        else:
            sections = parse_page(payload, spec, page.number)
        if isinstance(text, str):
            inference["response_chars"] = len(text)
            if len(text) <= MAX_RESPONSE_CHARS:
                try:
                    raw = text.encode("utf-8")
                except UnicodeEncodeError:
                    pass
                else:
                    inference["response_sha256"] = hashlib.sha256(raw).hexdigest()
                    if spec.include_raw:
                        inference["raw_text"] = text

    accepted = sum(section["status"] == "ok" for section in sections.values())
    status = "ok" if accepted == len(sections) else "partial" if accepted else "error"
    return {
        "page": page.number, "status": status, "source": page.source, "raster": page.raster,
        "inference": inference, "sections": sections,
    }


def extract_document(
    load_backend: Callable[[], Backend], *, spec: ExtractionSpec, pdf: Path | None = None,
    images: Sequence[Path] = (), limits: Limits = Limits(), table_joins: Sequence[TableJoin] = (),
) -> dict[str, Any]:
    """Prepare every source before a single model load, then extract each page once in order."""
    if (pdf is None) == (not images):
        raise ValueError("provide either one PDF or an ordered image sequence")
    if isinstance(images, (str, bytes)):
        raise ValueError("images must be a sequence of local file paths")
    joins = tuple(table_joins)
    validate_table_joins(joins)
    if joins and not spec.tables:
        raise ValueError("a table plan requires table extraction")

    with tempfile.TemporaryDirectory(prefix="pg-document-workflow-") as scratch:
        staged, renderers = _stage_inputs(Path(scratch), pdf, images, limits)
        backend = load_backend()
        pages = [_page_record(page, spec, backend) for page in staged]

    fields = merge_fields(pages, spec.fields)
    joined_tables = merge_tables(pages, joins)
    summary = {
        "pages": len(pages),
        **{f"pages_{status}": sum(page["status"] == status for page in pages) for status in ("ok", "partial", "error")},
        "field_conflicts": [field for field, info in fields.items() if info["status"] == "conflict"],
        "table_join_errors": [name for name, item in joined_tables.items() if item["status"] != "joined"],
    }
    complete = (
        summary["pages_ok"] == len(pages)
        and not summary["field_conflicts"]
        and not summary["table_join_errors"]
    )
    return {
        "schema_version": 1,
        "status": "complete" if complete else "incomplete",
        "configuration": {**asdict(spec), "fields": list(spec.fields), "intake_limits": asdict(limits)},
        "model": _metadata(backend),
        "rendering": renderers,
        "pages": pages,
        "fields": fields,
        "table_joins": joined_tables,
        "summary": summary,
    }


def write_report(destination: Path, report: dict[str, Any]) -> None:
    """Publish a complete private report without replacing an existing destination."""
    destination = Path(destination)
    pending: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent, prefix=".pg-doc-report-", suffix=".tmp", mode="w",
            encoding="utf-8", newline="\n", delete=False,
        ) as output:
            pending = Path(output.name)
            json.dump(report, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.link(pending, destination)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)

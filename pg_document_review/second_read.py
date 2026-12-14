"""Read one verified extraction raster again without generating review decisions."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from pg_document_workflow.contract import ExtractionSpec, parse_page
from pg_documents.intake import Limits, prepare
from pg_llava import deepseek

from .review import _norm, make_queue, read_json, require


def _verified_page(report, page, source, directory):
    settings = report["configuration"].get("intake_limits")
    require(isinstance(settings, dict) and settings.keys() == asdict(Limits()).keys(),
            "the report must record all original intake limits")
    limits = Limits(**settings)
    original = report["pages"][page - 1]
    try:
        manifest = prepare(source, directory, limits)
    except (OSError, RuntimeError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ValueError("could not prepare the supplied source under the original limits") from None
    origin = original["source"]
    require(all(origin[key] == value for key, value in manifest["source"].items()),
            "the supplied source differs from the original document")
    expected = len(report["pages"]) if origin["media_type"] == "application/pdf" else 1
    require(len(manifest["pages"]) == expected, "source page count differs from report")
    entry = manifest["pages"][origin["page"] - 1]
    require(entry["sha256"] == original["raster"]["sha256"], "raster digest differs from report")
    return directory / entry["image"]


def _comparison(section, name, value):
    if section["status"] != "ok":
        return "primary_unread"
    original = section["values"][name]
    if value is None:
        return "both_null" if original is None else "second_null"
    if original is None:
        return "primary_null"
    return "match" if _norm(original) == _norm(value) else "different"


def second_read(report, report_sha256, *, source: Path, page: int, port: int = 8001, include_response=False):
    """Ask a local Flash service about open fields on one explicitly selected page."""
    queue = make_queue(report, report_sha256)
    require(type(page) is int and 1 <= page <= len(queue["pages"]), "select an existing page")
    require(queue["fields"], "there are no fields awaiting review")
    spec = ExtractionSpec(fields=tuple(queue["fields"]))
    prompt = spec.prompt(page)
    with TemporaryDirectory(prefix="pg-second-read-") as temp:
        image = _verified_page(report, page, source, Path(temp) / "raster")
        try:
            result = deepseek.complete(prompt, image, hosted=False, port=port, model=deepseek.WEIGHTS)
        except (HTTPException, OSError, ValueError, RecursionError):
            raise ValueError("local 1214 read failed, check service, model ID and 8 MiB raster limit") from None

    require(result["reported_model"] == deepseek.WEIGHTS, "unexpected second read model")
    record = _record(report, queue, spec, page, result["text"], result["latency_ms"])
    if include_response:
        record["response_text"] = result["text"]
    return record


def _record(report, queue, spec, page, text, latency_ms):
    """Use the same strict decoder and comparisons at capture time and offline."""
    require(type(latency_ms) in (int, float) and 0 <= latency_ms < 1e12,
            "invalid second read latency")
    section = parse_page(text, spec, page)["fields"]
    if section["status"] != "ok":
        raise ValueError(f"invalid second read: {section['code']}")
    primary = report["pages"][page - 1]["sections"]["fields"]
    return {
        "schema_version": 1,
        "kind": "pg-document-second-read",
        "requires_human_review": True,
        "report_sha256": queue["report_sha256"],
        "evidence": queue["pages"][page - 1],
        "reported_model": deepseek.WEIGHTS,
        "latency_ms": latency_ms,
        "prompt_sha256": sha256(spec.prompt(page).encode()).hexdigest(),
        "response_sha256": sha256(text.encode()).hexdigest(),
        "fields": {
            name: {"value": value, "comparison": _comparison(primary, name, value)}
            for name, value in section["values"].items()
        },
    }


def replay_readings(report, report_sha256, paths):
    """Rebuild the advisory section without contacting a service or changing candidates."""
    queue = make_queue(report, report_sha256)
    count = len(queue["pages"])
    require(1 <= len(paths) <= count <= 50, "provide at most one second read per report page")
    require(queue["fields"], "there are no fields awaiting review")
    spec = ExtractionSpec(fields=tuple(queue["fields"]))
    verified = {}
    for path in paths:
        saved, digest = read_json(path)
        require(isinstance(saved, dict) and "response_text" in saved,
                "offline replay requires a second read saved with --include-response")
        text = saved.pop("response_text")
        require(saved.get("report_sha256") == report_sha256, "second read belongs to a different report")
        evidence = saved.get("evidence")
        require(isinstance(evidence, dict), "missing second read evidence")
        page = evidence.get("page")
        require(type(page) is int and 1 <= page <= count, "invalid second read page")
        require(page not in verified, "duplicate second read for one page")
        # JSON booleans and floats can compare equal to integer identifiers in Python.
        require(type(saved.get("schema_version")) is int and saved.get("requires_human_review") is True
                and all(type(evidence.get(key)) is int for key in ("source_index", "source_page")),
                "invalid second read identifiers or review policy")
        record = _record(report, queue, spec, page, text, saved.get("latency_ms"))
        require(saved == record, "second read does not match the original page, prompt, model or response")
        verified[page] = (record, digest)

    fields = {name: [] for name in spec.fields}
    pages = []
    for page in sorted(verified):
        record, digest = verified[page]
        pages.append({"page": page, "file_sha256": digest, "response_sha256": record["response_sha256"]})
        for name in fields:
            fields[name].append({"page": page, **record["fields"][name]})
    return {
        "requires_human_review": True,
        "reported_model": deepseek.WEIGHTS,
        "pages": pages,
        "pages_without_second_read": [n for n in range(1, count + 1) if n not in verified],
        "fields": fields,
    }

"""Prepare and resolve human review without rewriting model evidence."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from pg_documents.contract import FIELD, FIELD_LIMIT, cell

LIMIT = 32 * 1024 * 1024
DIGEST = re.compile(r"[a-f0-9]{64}")
REVIEWER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}")
FIELD_STATES = {"observed", "missing", "unknown", "conflict"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(pairs):
    document = {}
    for key, value in pairs:
        require(key not in document, "duplicate JSON property")
        document[key] = value
    return document


def _invalid_number(_value):
    raise ValueError("non-finite JSON number")


def read_json(path):
    path = Path(path)
    require(path.is_file(), "input must be a local regular JSON file")
    with path.open("rb") as source:
        data = source.read(LIMIT + 1)
    require(len(data) <= LIMIT, "JSON exceeds the 32 MiB input limit")
    try:
        return json.loads(data, object_pairs_hook=_unique, parse_constant=_invalid_number), sha256(data).hexdigest()
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid JSON encoding or nesting") from error


def publish_json(path, document):
    """Atomically create a private receipt without replacing an existing path."""
    target = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", delete=False) as stream:
        staging = Path(stream.name)
        try:
            json.dump(document, stream, allow_nan=False, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    try:
        os.link(staging, target)
    finally:
        staging.unlink()


def _nonempty(value, limit):
    return cell(value, nullable=False, limit=limit) and bool(value.strip())


def _positive(value):
    return type(value) is int and value >= 1


def _norm(value):
    # Same comparison semantics as the extraction workflow. Preserve original display strings.
    return unicodedata.normalize("NFC", value).strip()


def _pages(report):
    rows = report.get("pages")
    require(isinstance(rows, list) and rows, "report has no source pages")
    pages = {}
    source_mode = None
    pdf_digest = None
    for position, row in enumerate(rows, 1):
        require(isinstance(row, dict) and type(row.get("page")) is int and row["page"] == position,
                "source pages must be ordered and numbered once")
        source, raster = row.get("source"), row.get("raster")
        require(isinstance(source, dict) and isinstance(raster, dict)
                and _positive(source.get("index")) and _positive(source.get("page")),
                "report is missing validated page provenance")
        digests = (source.get("sha256"), raster.get("sha256"))
        require(all(isinstance(x, str) and DIGEST.fullmatch(x) for x in digests),
                "report contains an invalid page hash")
        media_type = source.get("media_type")
        require(media_type in ("application/pdf", "image/png", "image/jpeg"), "invalid source media type")
        mode = "pdf" if media_type == "application/pdf" else "images"
        source_mode = source_mode or mode
        require(source_mode == mode, "report mixes PDF and independent image sources")
        if mode == "pdf":
            pdf_digest = pdf_digest or digests[0]
            require(source["index"] == 1 and source["page"] == position and digests[0] == pdf_digest,
                    "PDF page provenance disagrees with its single source")
        else:
            require(source["index"] == position and source["page"] == 1,
                    "image page provenance disagrees with its input order")
        pages[position] = {"page": position, "source_index": source["index"], "source_page": source["page"],
                           "source_sha256": digests[0], "raster_sha256": digests[1]}
    return pages


def _expected_observations(report, names, tables):
    field_pages = {name: [] for name in names}
    missing = {name: [] for name in names}
    unread = []
    for page in report["pages"]:
        sections = page.get("sections")
        inference = page.get("inference")
        selected = {"fields", "tables"} if tables else {"fields"}
        require(isinstance(sections, dict) and set(sections) == selected
                and all(isinstance(value, dict) and value.get("status") in ("ok", "error")
                        for value in sections.values()), "missing or invalid page sections")
        ok_sections = sum(value["status"] == "ok" for value in sections.values())
        expected_state = "ok" if ok_sections == len(sections) else "partial" if ok_sections else "error"
        require(isinstance(inference, dict) and inference.get("status") in ("ok", "error")
                and (inference["status"] == "ok" or not ok_sections)
                and page.get("status") == expected_state, "page status contradicts its inference or sections")
        fields = sections["fields"]
        if fields["status"] == "error":
            unread.append(page["page"])
            continue
        require(isinstance(fields.get("values"), dict), "invalid page field section")
        values = fields["values"]
        require(set(values) == set(names), "page field names disagree with configuration")
        for name in names:
            value = values[name]
            require(cell(value, limit=FIELD_LIMIT), "invalid extracted field value")
            if value is None:
                missing[name].append(page["page"])
            else:
                field_pages[name].append({"page": page["page"], "value": value})
    return field_pages, missing, unread


def extraction(report):
    require(isinstance(report, dict) and type(report.get("schema_version")) is int
            and report["schema_version"] == 1 and report.get("status") in ("complete", "incomplete"),
            "unsupported document extraction report")
    configuration = report.get("configuration")
    fields = report.get("fields")
    require(isinstance(configuration, dict) and isinstance(configuration.get("fields"), list)
            and type(configuration.get("tables")) is bool
            and isinstance(fields, dict), "report is missing field configuration")
    names = configuration["fields"]
    require(names and len(names) <= 32 and all(isinstance(name, str) and FIELD.fullmatch(name) for name in names)
            and len(set(names)) == len(names) and set(fields) == set(names), "invalid requested field names")
    pages = _pages(report)
    raw, absent, unread = _expected_observations(report, names, configuration["tables"])
    states = {}
    for name in names:
        field = fields[name]
        require(isinstance(field, dict) and field.get("status") in FIELD_STATES
                and "value" in field and isinstance(field.get("candidates"), list), "invalid merged field state")
        candidates, seen = [], set()
        for item in field["candidates"]:
            require(isinstance(item, dict) and cell(item.get("value"), nullable=False, limit=FIELD_LIMIT)
                    and isinstance(item.get("observations"), list) and item["observations"], "invalid field candidate")
            key = _norm(item["value"])
            require(key not in seen, "duplicate normalized candidate")
            seen.add(key)
            provenance = []
            for obs in item["observations"]:
                require(isinstance(obs, dict) and _positive(obs.get("page")) and obs["page"] in pages
                        and cell(obs.get("value"), nullable=False, limit=FIELD_LIMIT) and _norm(obs["value"]) == key,
                        "invalid candidate observation")
                provenance.append({"page": obs["page"], "value": obs["value"]})
            require(any(obs["value"] == item["value"] for obs in provenance), "candidate has no original value")
            candidates.append({"value": item["value"], "observations": provenance})
        flattened = sorted((obs for c in candidates for obs in c["observations"]), key=lambda x: x["page"])
        require(flattened == raw[name] and field.get("reported_missing_pages") == absent[name]
                and field.get("unread_pages") == unread, "merged field provenance disagrees with page sections")
        status = ("conflict" if len(candidates) > 1 else "observed" if candidates else "unknown" if unread else "missing")
        require(field["status"] == status and field.get("value") ==
                (candidates[0]["value"] if status == "observed" else None), "merged field state contradicts observations")
        states[name] = {"status": status, "value": field["value"], "candidates": candidates,
                        "reported_missing_pages": absent[name], "unread_pages": unread}
    return pages, states


def make_queue(report, report_sha256, *, include_agreed=False):
    pages, states = extraction(report)
    open_fields = {}
    for name, state in states.items():
        if include_agreed or state["status"] != "observed" or state["unread_pages"] or not _nonempty(state["value"], FIELD_LIMIT):
            open_fields[name] = state
    return {"schema_version": 1, "kind": "pg-document-review-queue", "report_sha256": report_sha256,
            "extraction_status": report["status"], "pages": list(pages.values()), "fields": open_fields,
            "decision_template": {"schema_version": 1, "report_sha256": report_sha256,
                                  "reviewer": "", "decisions": []}}


def _decision_sources(row, pages):
    positions = row.get("evidence")
    require(isinstance(positions, list) and positions and len(positions) <= len(pages),
            "each decision needs raster evidence")
    sources = []
    seen = set()
    for item in positions:
        require(isinstance(item, dict) and set(item) == {"page", "raster_sha256"}
                and _positive(item["page"]) and item["page"] in pages and item["page"] not in seen,
                "invalid or duplicate evidence page")
        page = pages[item["page"]]
        require(item["raster_sha256"] == page["raster_sha256"], "review references different raster content")
        seen.add(item["page"])
        sources.append(page)
    return sources


def resolve(report, report_sha256, decision_file, decisions_sha256, *, require_reviewed=False):
    pages, states = extraction(report)
    require(isinstance(decision_file, dict) and
            set(decision_file) == {"schema_version", "report_sha256", "reviewer", "decisions"}
            and type(decision_file["schema_version"]) is int and decision_file["schema_version"] == 1
            and decision_file["report_sha256"] == report_sha256,
            "review decisions do not bind to this exact extraction report")
    reviewer = decision_file["reviewer"]
    require(isinstance(reviewer, str) and REVIEWER.fullmatch(reviewer), "provide a short reviewer identifier")
    rows = decision_file["decisions"]
    require(isinstance(rows, list) and len(rows) <= len(states), "invalid decision count")
    field_results = {}
    for row in rows:
        require(isinstance(row, dict) and set(row) == {"field", "action", "value", "reason", "evidence"},
                "a decision must contain field, action, value, reason and evidence")
        name, action, value, reason = (row[key] for key in ("field", "action", "value", "reason"))
        require(isinstance(name, str) and name in states and name not in field_results, "unknown or repeated decision field")
        require(action in ("accept", "correct", "absent") and _nonempty(reason, 1000), "invalid review action or reason")
        sources = _decision_sources(row, pages)
        if action == "absent":
            require(value is None and {source["page"] for source in sources} == set(pages),
                    "marking a field absent requires reviewing every page and a null value")
        else:
            require(_nonempty(value, FIELD_LIMIT), "the accepted or corrected field requires nonempty text")
        if action == "accept":
            source_pages = {source["page"] for source in sources}
            require(any(obs["page"] in source_pages and obs["value"] == value
                        for item in states[name]["candidates"] for obs in item["observations"]),
                    "accept must cite a page on which the model emitted the exact value")
        field_results[name] = {"status": "reviewed_absent" if action == "absent" else "reviewed",
                               "value": value, "action": action, "reason": reason, "evidence": sources}
    for name, state in states.items():
        if name not in field_results:
            valid = (state["status"] == "observed" and not state["unread_pages"] and not require_reviewed
                     and _nonempty(state["value"], FIELD_LIMIT))
            if valid:
                sources = [pages[obs["page"]] for obs in state["candidates"][0]["observations"]]
                field_results[name] = {"status": "model_only", "value": state["value"], "evidence": sources}
            else:
                field_results[name] = {"status": "unresolved", "value": None, "model_status": state["status"],
                                       "unread_pages": state["unread_pages"]}
    unresolved = [name for name in states if field_results[name]["status"] == "unresolved"]
    return {"schema_version": 1, "kind": "pg-document-field-resolution", "report_sha256": report_sha256,
            "decisions_sha256": decisions_sha256, "reviewer": reviewer, "extraction_status": report["status"],
            "status": "incomplete" if unresolved else "complete", "unresolved_fields": unresolved,
            "fields": {name: field_results[name] for name in states}, "scope": "field values only"}

"""Evidence-preserving field aggregation and operator-declared table continuations."""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from typing import Any, Sequence

from pg_documents.contract import FIELD, object_once

MAX_PLAN_BYTES = 64 * 1024


@dataclass(frozen=True)
class TableFragment:
    page: int
    table: int

    def __post_init__(self) -> None:
        if type(self.page) is not int or not 1 <= self.page <= 50:
            raise ValueError("table-plan page must be an integer between 1 and 50")
        if type(self.table) is not int or not 1 <= self.table <= 12:
            raise ValueError("table-plan table must be an integer between 1 and 12")

    def record(self) -> dict[str, int]:
        return {"page": self.page, "table": self.table}


@dataclass(frozen=True)
class TableJoin:
    name: str
    fragments: tuple[TableFragment, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not FIELD.fullmatch(self.name):
            raise ValueError("table-plan join names must be ASCII identifiers")
        if not isinstance(self.fragments, tuple) or not 2 <= len(self.fragments) <= 50:
            raise ValueError("each table-plan join requires two to 50 fragments")
        if any(not isinstance(fragment, TableFragment) for fragment in self.fragments):
            raise ValueError("table-plan fragments must have a page and table")
        pages = tuple(fragment.page for fragment in self.fragments)
        if pages != tuple(sorted(set(pages))):
            raise ValueError("table-plan fragments must be on strictly increasing pages")


def validate_table_joins(joins: Sequence[TableJoin]) -> None:
    if len(joins) > 20:
        raise ValueError("table plan supports at most 20 joins")
    names: set[str] = set()
    fragments: set[TableFragment] = set()
    for join in joins:
        if not isinstance(join, TableJoin) or join.name in names:
            raise ValueError("table-plan joins require distinct names")
        if fragments.intersection(join.fragments):
            raise ValueError("a table fragment may be used by only one join")
        names.add(join.name)
        fragments.update(join.fragments)


def parse_table_plan(payload: bytes) -> tuple[TableJoin, ...]:
    if len(payload) > MAX_PLAN_BYTES:
        raise ValueError("table plan exceeds the byte limit")
    try:
        root = json.loads(payload.decode("utf-8"), object_pairs_hook=object_once)
    except (ValueError, RecursionError) as exc:
        raise ValueError("table plan must be one UTF-8 JSON object with unique keys") from exc
    if not isinstance(root, dict) or not 1 <= len(root) <= 20:
        raise ValueError("table plan must declare one to 20 joins")
    output = []
    for name, refs in root.items():
        if not isinstance(refs, list) or not 2 <= len(refs) <= 50 or any(
            not isinstance(ref, dict) or set(ref) != {"page", "table"} for ref in refs
        ):
            raise ValueError("each table-plan join requires two to 50 page and table records")
        output.append(TableJoin(name, tuple(TableFragment(**ref) for ref in refs)))
    validate_table_joins(output)
    return tuple(output)


def _normalize(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip()


def merge_fields(pages: Sequence[dict[str, Any]], fields: Sequence[str]) -> dict[str, dict[str, Any]]:
    result = {}
    for field in fields:
        by_value: dict[str, dict[str, Any]] = {}
        missing, unread = [], []
        for page in pages:
            number = page["page"]
            section = page["sections"]["fields"]
            if section["status"] != "ok":
                unread.append(number)
                continue
            original = section["values"][field]
            if original is None:
                missing.append(number)
                continue
            candidate = by_value.setdefault(_normalize(original), {"value": original, "observations": []})
            candidate["observations"].append({"page": number, "value": original})
        candidates = list(by_value.values())
        status = (
            "conflict" if len(candidates) > 1 else
            "observed" if candidates else
            "unknown" if unread else "missing"
        )
        result[field] = {
            "status": status,
            "value": candidates[0]["value"] if status == "observed" else None,
            "candidates": candidates,
            "reported_missing_pages": missing,
            "unread_pages": unread,
        }
    return result


def merge_tables(pages: Sequence[dict[str, Any]], joins: Sequence[TableJoin]) -> dict[str, dict[str, Any]]:
    result = {}
    for join in joins:
        errors, rows = [], []
        columns = None
        expected_header = None
        conflict = False
        for ref in join.fragments:
            if ref.page > len(pages):
                errors.append({"code": "page_unavailable", **ref.record()})
                continue
            section = pages[ref.page - 1]["sections"]["tables"]
            if section["status"] != "ok":
                errors.append({"code": "table_section_unavailable", **ref.record()})
                continue
            if ref.table > len(section["values"]):
                errors.append({"code": "fragment_unavailable", **ref.record()})
                continue
            fragment = section["values"][ref.table - 1]
            header = tuple(_normalize(value) for value in fragment["columns"])
            if not all(header) or len(header) != len(set(header)):
                errors.append({"code": "ambiguous_headers", **ref.record()})
                conflict = True
                continue
            if expected_header is None:
                columns, expected_header = fragment["columns"], header
            elif header != expected_header:
                errors.append({"code": "header_mismatch", **ref.record()})
                conflict = True
            rows.extend({
                **ref.record(), "row": index, "values": row,
            } for index, row in enumerate(fragment["rows"], 1))
        result[join.name] = {
            "status": "conflict" if conflict else "unavailable" if errors else "joined",
            "fragments": [ref.record() for ref in join.fragments],
            "columns": None if errors else columns,
            "rows": [] if errors else rows,
            "errors": errors,
        }
    return result

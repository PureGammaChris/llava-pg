"""Multipage visual document extraction and cross-page reconciliation."""

from .contract import ExtractionSpec
from .merge import TableFragment, TableJoin, parse_table_plan
from .workflow import extract_document, write_report

__all__ = ["ExtractionSpec", "TableFragment", "TableJoin", "extract_document", "parse_table_plan", "write_report"]

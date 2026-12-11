#!/usr/bin/env bash
# Run from the repository root, using the dependencies in the PG deployment guide.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s ascend/tests -v
python -m unittest discover -s pg_documents/tests -v
python -m unittest discover -s pg_eval/tests -v
python -m unittest discover -s pg_acceptance/tests -v
python -m unittest discover -s pg_dataset/tests -v
python -m unittest discover -s pg_document_workflow/tests -v
python -m unittest discover -s pg_document_review/tests -v

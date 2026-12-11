# Human review for PG document extraction

PG maintains this companion to the [multipage workflow](../pg_document_workflow/README.md). It creates a review queue and a separate field-resolution receipt tied to the original extraction report. Original model responses, page errors and table fragments remain available in the extraction report.

```bash
python -m pg_document_review queue --report extraction.json --output review.json
```

The queue includes page and raster identifiers, the original field candidates and their page observations, pages the model marked missing and pages the runtime could not read. Review a copy of the original document or rasters under the same intake and DPI settings. Use `--include-agreed` to add all fields to the queue.

Copy the queue's `decision_template` to a separate JSON file, enter a reviewer identifier and add decisions. For each decision use the exact `page` and `raster_sha256` from the queue's page inventory and record the reason. For example, a decision on a visible invoice identifier has this shape. Replace the example digest with the actual raster digest.

```json
{
  "field": "invoice_id",
  "action": "correct",
  "value": "INV-002",
  "reason": "The last digit is legible in the original page image.",
  "evidence": [
    {"page": 2, "raster_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}
  ]
}
```

Use `accept` for an exact candidate emitted by the model on a cited page. Use `correct` to transcribe a value from the cited raster. Use `absent` with `null` only after reviewing every page. A field with an unresolved conflict, missing value, blank value or unread page stays unresolved without a review decision.

```bash
python -m pg_document_review resolve --report extraction.json \
  --decisions decisions.json --output field-resolution.json --require-reviewed
```

Without `--require-reviewed`, a nonblank model value can be carried forward with the `model_only` status when all page field sections were read and there was no conflict. Use `--require-reviewed` to require a human decision on every released field. Exit code 0 means all fields are resolved under the selected policy, 1 writes an incomplete receipt and 2 rejects invalid input. The receipt describes fields only. It does not resolve table joins or replace the original report.

The receipt records hashes of the exact extraction and decision files. The reviewer field is an operator identifier. The application does not verify a human's identity or the correctness of their transcription. Store reports and decisions in a private directory. New files are created with mode 0600 and existing output paths are never overwritten.

# Human review for PG document extraction

PG maintains this companion to the [multipage workflow](../pg_document_workflow/README.md). It creates a review queue and a separate field-resolution receipt tied to the original extraction report. Original model responses, page errors and table fragments remain available in the extraction report.

```bash
python -m pg_document_review queue --report extraction.json --output review.json
```

The queue includes page and raster identifiers, the original field candidates and their page observations, pages the model marked missing and pages the runtime could not read. Review a copy of the original document or rasters under the same intake and DPI settings. Use `--include-agreed` to add all fields to the queue.

## Optional second reading with Flash 1214

When values conflict, ask [DeepSeek V4.1 Flash 1214](../docs/DEEPSEEK_1214.md) to read one page independently before reviewing the candidates. Use the repository checkout with the document requirements and the current `./ascend` package installed. For example, inspect page 2 of the PDF used to produce `extraction.json`.

```bash
python -m pg_document_review second-read --report extraction.json \
  --source scan.pdf --page 2 --port 8001 --output page-2-second-read.json
```

For ordered images, supply the original image for that page as `--source`. Page numbers always start at 1 in the report. The command reuses the stored intake limits and checks both the source and rendered PNG hashes. If the report has no open fields, the selected page cannot be reproduced or the destination already exists, it stops before contacting the model.

Use a trusted service listening on `127.0.0.1` that serves `deepseek-ai/DeepSeek-V4.1-Flash-1214`. Verify the actual checkpoint at the server. Only the selected PNG (up to 8 MiB), its page number, the open field names and transcription instructions are sent. All visible page content is included. The prompt omits previous predictions. The command never selects the hosted API or forwards API keys.

The output binds each new reading to the original report and page. Compare it to the original observation **on that page**. A `match` uses Unicode NFC and strips surrounding whitespace. A `different` value may still match a candidate elsewhere. `primary_unread` means the original section failed. The other outcomes identify which model returned null. Null can mean illegible text.

Exit 0 means a private advisory file was written. A failed request, wrong model ID, incomplete generation, invalid page or invalid field set exits 2 without publishing. Even two matching readings require a separate human decision. The advisory file cannot be submitted to `resolve`.

## Replay saved readings offline

To compare a disputed field across pages, add `--include-response` when generating each advisory file. This stores the exact validated answer in addition to the parsed values. It can expose document contents. Keep these files in a private directory. The default omits the answer text, so older files and default outputs require a fresh reading for replay.

For a two-page PDF, capture the answers locally, then run the final command with the service shut down.

```bash
python -m pg_document_review second-read --report extraction.json \
  --source scan.pdf --page 1 --include-response --output read-1.json &&
python -m pg_document_review second-read --report extraction.json \
  --source scan.pdf --page 2 --include-response --output read-2.json &&
python -m pg_document_review queue --report extraction.json \
  --second-read read-1.json --second-read read-2.json --output assisted-review.json
```

The queue command requires the original extraction report and the saved files. It does not read source images or call a model. It checks the exact report digest, page and raster identity, reported model ID and reconstructed prompt. It hashes and parses the saved answer again, then recomputes every comparison against that page’s original observation. A duplicate page or any invalid file rejects the whole request with exit code 2. This detects inconsistencies. It cannot authenticate the author or a service that misreports its model.

- `second_reads.pages` lists each supplied page in numerical order with the file and answer digests.
- `second_reads.fields` groups observations by open field. `--include-agreed` expands the original queue only. The raw answer stays in the input file.
- `second_reads.pages_without_second_read` lists missing pages. Omitted pages are distinct from readings that returned null. For example, pass just `--second-read read-2.json` to review a single page.

The original candidates and empty decision template remain unchanged. If only Flash found a value, review the original raster and use `correct` when justified. A Flash observation alone cannot support `accept`.

## Record a decision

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

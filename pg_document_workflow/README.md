# Multipage visual document extraction

> **Maintained by PG.**

PG's document workflow runs LLaVA on one local PDF or an explicitly ordered collection of PNG and JPEG pages. It loads the model once after validating and rasterizing the input. Each page is sent once with its own page-numbered prompt. Field and table results are validated independently, with source evidence carried into the document report.

## Install and run

Follow the [LLaVA deployment guide](../docs/ASCEND_RUNTIME.md) for your PyTorch and torchvision stack and local Hugging Face-format checkpoint. On Huawei Ascend, install the matching CANN and torch_npu environment first. The same workflow accepts `--device npu:0`, `--device cuda:0`, or the default `--device cpu`. Model loading is offline.

From the repository root, install the packages and run with a local checkpoint.

```bash
python -m pip install -r pg_documents/requirements.txt
python -m pip install -e './ascend[model]'

MODEL=/models/llava-onevision-0.5b
python -m pg_document_workflow extract --model "$MODEL" --device cpu \
  --pdf scan.pdf --dpi 144 --field document_id --field amount --tables \
  --output extraction.json
```

For individual raster pages, give `--image` once for each page in the order it should be read. Use `--field` without `--tables` for fields only. Use `--tables` without `--field` for tables only.

```bash
python -m pg_document_workflow extract --model "$MODEL" --device npu:0 \
  --image page-first.png --image page-second.jpg --field document_id --output extraction-npu.json
```

The PDF path reads the images rendered from the pages. The workflow does not give the model a PDF text layer or file path. All source hashes and page numbers in the report come from the application. A model-supplied page number must match before that page can contribute a value.

## Output and failure behavior

The default decoder accepts one JSON object. For example, a request for a code and tables on page two accepts an object in this shape.

```json
{
  "page": 2,
  "fields": {"code": "0042"},
  "tables": [{"columns": ["项目", "金额"], "rows": [["配件", "¥1,200.00"], ["运费", null]]}]
}
```

Fields accept nonblank strings and null. Tables preserve column order and original string formatting. Missing or malformed sections produce separate machine-readable errors. For example, a table row with an incorrect width does not erase otherwise valid fields. Duplicate JSON keys, prose outside the JSON, and a wrong page number reject the response as a whole. A response at the full token cap is rejected conservatively because the backend does not expose whether an end token was emitted.

If your checkpoint reliably wraps JSON in Markdown, add `--allow-json-fence`. It unwraps one JSON-labelled fence covering the entire response. The same strict validation then applies to the object. The report records `response_transport` as `fenced_json` for that page and retains the digest of the original output. This option does not extract a JSON substring from surrounding prose.

| Exit | Outcome |
| --- | --- |
| `0` | Report saved and requested sections accepted on all pages. No field conflict or failed table join. |
| `1` | Report saved with a scoped extraction error, a field conflict or a failed table join. |
| `2` | Invocation, intake, model initialization or report publication failed. A new report was not published. |

A complete report is a structural result. An accepted null is a model observation of a missing or unreadable field. It remains visible in the aggregate as missing and does not indicate ground-truth accuracy. No document-level accuracy threshold or automated payout decision is included.

Use a new output path. The CLI publishes an owner-readable local JSON file without replacing an existing result. Its standard output is a short JSON summary. The detail file includes configuration, model identity and renderer information, source and raster hashes, page results, prompt and response hashes, generated token counts where available, and merged evidence.

## Reconcile fields across pages

Field values are grouped using Unicode NFC and outer whitespace normalization. The report preserves each original value and its page. Numeric conversion and fuzzy matching are outside this workflow.

| Field state | Meaning |
| --- | --- |
| `observed` | The accepted pages yielded one unique value. Check `unread_pages` for failed sections. |
| `conflict` | Accepted pages yielded multiple distinct values. The aggregate value is null and all candidates remain visible. |
| `missing` | Every page accepted the field section and returned null for this field. |
| `unknown` | No value was accepted, and at least one page's field section failed. |

## Join declared table fragments

Two tables can have the same headers and still be unrelated. Tables remain page-scoped by default. To declare a continuation, pass `--tables --table-plan joins.json` with exact one-based fragment references.

```json
{
  "line_items": [
    {"page": 1, "table": 1},
    {"page": 2, "table": 1}
  ]
}
```

Each join lists distinct pages in ascending order. A fragment can belong to only one join. Headers must be nonblank, distinct within their table, and match in order after Unicode NFC and outer whitespace normalization. A missing fragment or incompatible header blocks the joined rows. Original page tables remain in the report. A successful join preserves the source page, table and row number for each row.

## Limits and evidence

Source bytes, page count and decoded pixels are bounded. Keep source files unchanged during processing. Temporary raster files are removed when the run finishes. The runtime has its own image and context limits, so a raster that passes intake can still be rejected at inference. Reduce PDF DPI explicitly if it exceeds a limit and record the changed setting.

Raw generated text is omitted by default. `--include-raw` retains bounded response text for investigation. Even without raw text, accepted values can expose sensitive content. Restrict access and retention for sources, derived reports, and temporary material. Process untrusted documents in an isolated worker with resource limits. Application input limits do not sandbox media parsers.

The tests exercise real PDF rasterization, ordered image handling, strict and fenced decoding, scoped failures, field conflicts, table continuation and atomic report publication. Deterministic test backends cover orchestration without using model weights. Hardware performance and accuracy on business documents require separate validation.

```bash
python -m unittest discover -s pg_document_workflow/tests -v
```

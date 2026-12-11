# Scanned document intake and structured extraction

> **Maintained by PG.**

This local pipeline converts a PDF, PNG, or JPEG into page PNGs and a hash manifest. It is a preprocessing and verification layer for the [LLaVA runtime](../docs/ASCEND_RUNTIME.md). It does not read the PDF text layer. The model only sees the selected page and a prompt with field names. Reference answers stay outside the model-facing input.

```sh
python -m pip install -r pg_documents/requirements.txt

# Optional demo. Use a local font that covers Simplified Chinese.
font=$(fc-match 'Noto Sans CJK SC' -f '%{file}')
font_index=$(fc-match 'Noto Sans CJK SC' -f '%{index}')
python -m pg_documents.demo sample --font "$font" --font-index "$font_index"

python -m pg_documents prepare sample/synthetic-scan.pdf pages --dpi 72
prompt=$(python -m pg_documents prompt --page 1 --field document_id --field amount)
```

With the [LLaVA inference package installed](../docs/ASCEND_RUNTIME.md), pass the generated image and prompt to the runtime. The example uses an offline OneVision snapshot on Ascend. Use the corresponding device only after preflight.

```sh
python -m pg_llava infer --device npu:0 --offline --model /models/onevision-0.5b \
  --image pages/page-0001.png --prompt "$prompt" --max-new-tokens 192 > run.json
python -c 'import json, sys; sys.stdout.write(json.load(sys.stdin)["text"])' < run.json > response.json
```

Save the raw response and supply the gold file separately when computing scores. A small model can omit fields, emit extra text, or miss tiny characters. Retain failures in benchmark results.

```sh
python -m pg_documents validate response.json \
  --page 1 --field document_id --field amount --reference sample/reference.json
```

The extraction contract accepts one object with `page`, `fields`, and `tables`. Requested fields must be strings or explicit nulls. Table rows have the exact width given by `columns`. Code fences, duplicate keys, extra fields, wrong pages, and inconsistent table rows fail validation. A schema pass says the response can be parsed. It gives no evidence that the values were read correctly. The optional gold comparison measures field exact match, omissions, spurious values, character error rate under Unicode NFC and outer whitespace normalization, and exact table match. Field character error rate can exceed one when insertions outnumber reference characters. Table exact match uses the original values and order.

The manifest records source and PNG hashes, RGB pixel hashes, dimensions, and the rendering versions. It omits source filenames, file metadata, and model outputs. Pixel data can still contain sensitive information. Process approved documents locally, use private directories, and apply access, retention, and deletion rules to source, pages, prompts, and results. Run PDF rendering inside a restricted worker with CPU, memory, execution time, and filesystem controls for any untrusted intake. Application budgets cap bytes, page count, and decoded pixels. Those budgets do not sandbox the parser.

At model intake, verify that the page satisfies the model's own pixel limit as well. Change DPI explicitly when a document exceeds the raster budget and record the change with the run. Review tiny print, rotated scans, tables with merged cells, and long pages on separate evaluation slices. For a production rollout, hold out authorized real Chinese documents by source, template and date. The included Chinese demo and tests exercise the pipeline and schema. They do not estimate OCR accuracy.

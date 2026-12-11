# Multipage document workflow CPU evidence

> **Maintained by PG.**

The document CLI processed a raster-only, two-page synthetic PDF using the [public OneVision 0.5B checkpoint](CPU_SMOKE_EVIDENCE.md). Both pages had the same dispatch-slip layout, with a different large numeric code on each. The workflow rendered both pages at 72 DPI, loaded the model once, and generated an independent response for each page in document order.

| Page | Printed code | Code in generated response | Strict response validation |
| --- | --- | --- | --- |
| 1 | `41952` | `41952` | `invalid_json` |
| 2 | `87306` | `87306` | `invalid_json` |

Both responses contained the correct page number and code inside a Markdown JSON fence. The strict parser required a bare JSON object, rejected both responses, and kept the field status `unknown`, with pages 1 and 2 marked unread. The CLI published an `incomplete` report with exit code 1. Both generations finished below the 60-token cap, with 1,585 input and 32 output tokens each. With raw capture explicitly enabled for these synthetic inputs, the report preserved both original responses and their SHA-256 hashes. Its file mode was `0600`.

The same PDF was run again with `--allow-json-fence`. Both page responses passed, with transport `fenced_json` recorded for each. The document stayed `incomplete` with a `code` conflict and a null aggregate because the two observed values differed. The review CLI queued both candidates with their original page and raster digests.

A second PDF had two distinct page images with the same printed code `41952`. Its second page added a small bar below the code. With the same compatibility setting, both pages passed and the field aggregated to `41952` with observations on pages 1 and 2. The CLI returned `complete` and exit code 0. These small synthetic examples leave table extraction, production OCR quality, and accelerator execution for separate validation.

## Reproduce

Use Python, Pillow 13.0.0, pypdfium2 5.13.0, PDFium 153.0.7999.0, and the DejaVu Sans Bold font. The CPU run used PyTorch 2.8.0+cpu, Transformers 4.57.6, FP32, eager attention, and two PyTorch CPU threads. Follow the [runtime instructions](ASCEND_RUNTIME.md) to install the adapter, then point `MODEL` at the local OneVision snapshot pinned at `74dd0bf867a4cda7950c17663794267c60cf4b40`.

```bash
WORK=$(mktemp -d)
python - "$WORK" <<'PY'
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

work = Path(sys.argv[1])
font = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
header, key, value = (ImageFont.truetype(font, size) for size in (21, 22, 48))
pages = []
for code in ('41952', '87306'):
    page = Image.new('RGB', (256, 256), 'white')
    draw = ImageDraw.Draw(page)
    draw.rectangle((13, 13, 243, 243), outline='black', width=3)
    draw.text((128, 56), 'DISPATCH SLIP', font=header, fill='black', anchor='mm')
    draw.line((28, 84, 228, 84), width=2, fill='black')
    draw.text((128, 116), 'CODE', font=key, fill='black', anchor='mm')
    draw.text((128, 167), code, font=value, fill='black', anchor='mm')
    pages.append(page)
pages[0].save(work / 'dispatch-two-page.pdf', 'PDF', resolution=72.0,
              save_all=True, append_images=pages[1:], title='Synthetic dispatch slips',
              creationDate='D:20260101000000Z', modDate='D:20260101000000Z')
with_mark = pages[0].copy()
ImageDraw.Draw(with_mark).rectangle((111, 215, 143, 218), fill='#222222')
pages[0].save(work / 'dispatch-repeat-two-page.pdf', 'PDF', resolution=72.0,
              save_all=True, append_images=[with_mark], title='Synthetic dispatch slips with repeated codes',
              creationDate='D:20260101000000Z', modDate='D:20260101000000Z')
PY

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1
run=(python -m pg_document_workflow extract --model "$MODEL" --device cpu
     --revision 74dd0bf867a4cda7950c17663794267c60cf4b40
     --dpi 72 --field code --max-new-tokens 60 --include-raw)
strict_status=0
"${run[@]}" --pdf "$WORK/dispatch-two-page.pdf" --output "$WORK/report.json" || strict_status=$?
test "$strict_status" -eq 1

fenced_status=0
"${run[@]}" --allow-json-fence --pdf "$WORK/dispatch-two-page.pdf" \
  --output "$WORK/report-fenced.json" || fenced_status=$?
test "$fenced_status" -eq 1
python -m pg_document_review queue --report "$WORK/report-fenced.json" --output "$WORK/review-fenced.json"

"${run[@]}" --allow-json-fence --pdf "$WORK/dispatch-repeat-two-page.pdf" \
  --output "$WORK/report-repeat-fenced.json"
```

| Generated PDF | SHA-256 |
| --- | --- |
| `dispatch-two-page.pdf` | `9cceadc5d0ca1320f14842750ba0ab0dfd003afcbe25e0a6bf1ca38e90c83e63` |
| `dispatch-repeat-two-page.pdf` | `db97df7671412a3c7afdec593d82c772df6d1e01d2c49bb11a0af2e1ac651eed` |

Use raw capture only for approved data in a restricted directory.

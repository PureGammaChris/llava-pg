# OneVision CPU evidence

> **Maintained by PG.**

This record covers one public checkpoint and a small synthetic evaluation. It shows what the runtime generated and which outputs met the verifier contract. Real-document OCR, comparison across frontier models, and Ascend or CUDA performance require separate evidence.

## What the model returned

All six CPU requests produced text and no runtime errors. The strict score was **1/6**. Verifier coverage was **1/6**, with five format rejections. **0/3** groups passed both siblings.

| Item | Family | Expected | Raw model output | Strict result |
| --- | --- | --- | --- | --- |
| test-000-0 | Counting | `2` | `There is 1 blue circle visible.` | Invalid format |
| test-000-1 | Counting | `3` | `3` | Correct |
| test-003-0 | OCR | `97900` | `The code field contains the number 97900` | Invalid format |
| test-003-1 | OCR | `35825` | `The code field contains the number "35825` | Invalid format |
| test-004-0 | Table | `518` | `The AMOUNT cell for item E is 518` | Invalid format |
| test-004-1 | Table | `435` | `The AMOUNT cell for item E is 435` | Invalid format |

The [original prediction rows](evidence/onevision-cpu-synthetic-predictions.jsonl) can be scored directly against the regenerated tasks. The expected number appeared inside each OCR and table response, but those responses failed the value-only contract. The first counting response also gave the wrong number. Keep these failure modes separate when designing follow-up tests. A future structured decoder or parser should be defined before testing on fresh, protected fixtures. This smoke record does not establish accuracy for either approach.

## Configuration

- Checkpoint [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/74dd0bf867a4cda7950c17663794267c60cf4b40) at revision `74dd0bf867a4cda7950c17663794267c60cf4b40`.
- x86-64 CPU, Python 3.12, torch 2.8.0+cpu, torchvision 0.23.0+cpu, Transformers 4.57.6. FP32, eager attention, greedy generation, two PyTorch CPU threads.
- Seed 42 in the synthetic fixture generator. Select the first easy pair from each of count, OCR and table, using group IDs `test-000`, `test-003` and `test-004`. Keep each pair intact and use at most 12 generated tokens per item.
- The inference directory contains the selected images and prompts. The reference rows are copied in only after inference. The scorer checks the whole trimmed output against the answer format and retains errors, invalid and missing outputs in the denominator.

## Reproduce the image evaluation

Install the CPU stack described in [the runtime guide](ASCEND_RUNTIME.md). Point `MODEL` at the pinned, locally downloaded checkpoint. Run from the repository root. The fixture generator and verifier used for this record are available at commit `0e581ae`.

```bash
set -euo pipefail
MODEL=/path/to/verified/onevision-snapshot
REVISION=74dd0bf867a4cda7950c17663794267c60cf4b40
WORK=$(mktemp -d)
python -m pg_eval fixtures --output "$WORK/all" --seed 42
python - "$WORK" <<'PY'
import shutil, sys
from pathlib import Path
from pg_eval.fixtures import write_jsonl
from pg_eval.verify import read_jsonl

root = Path(sys.argv[1])
source, selected = root / "all", root / "selected"
(selected / "images").mkdir(parents=True)
groups = {"test-000", "test-003", "test-004"}
tasks = [row for row in read_jsonl(source / "tasks-test.jsonl") if row["group"] in groups]
assert len(tasks) == 6 and {row["family"] for row in tasks} == {"count", "ocr", "table"}
for row in tasks:
    shutil.copyfile(source / row["image"], selected / row["image"])
write_jsonl(selected / "tasks-test.jsonl", tasks)
PY

run_status=0
MALLOC_ARENA_MAX=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m pg_eval run --backend llava --device cpu --model "$MODEL" --revision "$REVISION" \
  --offline --max-tokens 12 --data "$WORK/selected" --split test \
  --output "$WORK/predictions.jsonl" --timings "$WORK/timings.jsonl" || run_status=$?
if [ "$run_status" -gt 1 ]; then exit "$run_status"; fi

python - "$WORK" <<'PY'
import sys
from pathlib import Path
from pg_eval.fixtures import write_jsonl
from pg_eval.verify import read_jsonl

root = Path(sys.argv[1])
ids = {row["id"] for row in read_jsonl(root / "selected/tasks-test.jsonl")}
gold = [row for row in read_jsonl(root / "all/gold-test.jsonl") if row["id"] in ids]
write_jsonl(root / "selected/gold-test.jsonl", gold)
PY

python -m pg_eval score --data "$WORK/selected" --split test --predictions "$WORK/predictions.jsonl"
```

## Native video observation

A separate CPU smoke test used a two-second synthetic MP4. The video was red during the first second and blue during the second. With four sampled frames and a 12-token output cap, the decoded model response was `The two colors seen in order are red and blue.` This checks the native video call path and visible temporal order on one clip. It is separate from the six-image score.

```bash
ffmpeg -loglevel error -f lavfi -i 'color=red:s=96x96:d=1:r=4' \
  -f lavfi -i 'color=blue:s=96x96:d=1:r=4' \
  -filter_complex '[0:v][1:v]concat=n=2:v=1:a=0' "$WORK/colors.mp4"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pg_llava infer \
  --model "$MODEL" --revision "$REVISION" --device cpu --offline \
  --video "$WORK/colors.mp4" --video-frames 4 \
  --prompt 'Name the two colors seen in order.' --max-new-tokens 12
```

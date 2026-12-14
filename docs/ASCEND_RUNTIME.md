# PG LLaVA runtime on Huawei Ascend and NVIDIA CUDA

For DeepSeek V4.1 Flash, use the [separate 1214 service and offline checks](DEEPSEEK_1214.md). The LLaVA runtime below requires its own model family.

PG maintains this independent inference package for Hugging Face-format LLaVA checkpoints, with Huawei Ascend as the primary accelerator path. The original [LLaVA](https://github.com/haotian-liu/LLaVA) model, CUDA training scripts, and serving tools remain available with their original dependencies. The new package lives under `ascend/` and can use its own virtual environment.

## Models and validation

| Checkpoint family | Runtime inputs | Local evidence |
| --- | --- | --- |
| LLaVA 1.5 (`llava`) | Text, one image, chat history | Offline CPU integration with a generated tiny LLaVA checkpoint and actual Transformers generation |
| LLaVA-NeXT (`llava_next`) | Text, one image, chat history | Offline CPU integration with a generated tiny NeXT checkpoint. A published NeXT checkpoint replay remains pending |
| LLaVA-OneVision (`llava_onevision`) | Text, up to four images, or one short video. Each request can include chat history | Public 0.5B checkpoint exercised on CPU with single-image, multi-image, follow-up, and video inputs |
| Ascend `npu:<index>` and NVIDIA `cuda:<index>` | Same runtime API and explicit device placement | Device selection and failure behavior tested in software. PG on-card generation and performance measurements remain pending |

Use a standard Transformers checkpoint with a multimodal chat template and unquantized safetensors weights. For OneVision multi-image and video inputs, use an `ov` checkpoint. Raw legacy LLaVA checkpoints, separate LoRA/projector weights and quantized checkpoints are outside this runtime's load contract.

### Install on Ascend

1. On the target host, run `npu-smi info`. Use the [official TorchNPU compatibility matrix](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md) to select a matched driver/firmware, CANN, Python, PyTorch and `torch_npu` stack for that exact card and operating system.
2. Activate the vendor stack and its Python environment. For a conventional CANN Toolkit installation this includes `source /usr/local/Ascend/ascend-toolkit/set_env.sh`. Use the path for your installation. Install the PyTorch and TorchNPU wheels from the selected matrix row and a matching torchvision build. One matrix-listed example is CANN 8.5.0, torch 2.8.0 and torch-npu 2.8.0.post2, with torchvision 0.23.0 paired to torch 2.8.0. Verify that your hardware SKU and host image support that stack before installing it.
3. Install and test from the repository root.

```bash
python -m pip install -e './ascend[model,video]'
python -m pip check
python -m pg_llava probe --device npu:0
```

The probe allocates tensors, runs a synchronized matrix multiply and returns a JSON record with the selected device, precision and installed library versions. It exits nonzero if the adapter fails to initialize the requested device. Device indices are relative to visibility inside the process.

### Install for CUDA or CPU

For CUDA use a separate environment with the matched torch and torchvision CUDA wheels from the [PyTorch selector](https://pytorch.org/get-started/locally/) and compatible NVIDIA driver. Install the same `ascend[model,video]` package, then run `python -m pg_llava probe --device cuda:0`. This path does not import `torch_npu`.

For an offline CPU verification, install CPU wheels for torch and torchvision, install the package and run tests.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.8.0 torchvision==0.23.0
python -m pip install -e './ascend[model,video]'
python -m pg_llava probe --device cpu
OMP_NUM_THREADS=2 python -m unittest discover -s ascend/tests -v
```

### Run a pinned model

Start with the smaller OneVision checkpoint. Downloads happen only when the model is a Hub ID and a snapshot is unavailable locally. For offline operation, copy a vetted snapshot to the host first and pass `--model /path/to/checkpoint --offline`.

```bash
MODEL=llava-hf/llava-onevision-qwen2-0.5b-ov-hf
REVISION=74dd0bf867a4cda7950c17663794267c60cf4b40
DEVICE=npu:0
python -m pg_llava infer --model "$MODEL" --revision "$REVISION" --device "$DEVICE" \
  --image ./page.png --prompt 'List the visible table headers.' --max-new-tokens 64

python -m pg_llava infer --model "$MODEL" --revision "$REVISION" --device "$DEVICE" \
  --image ./page-before.png --image ./page-after.png \
  --prompt 'What changed between these two screenshots?' --max-new-tokens 96

python -m pg_llava infer --model "$MODEL" --revision "$REVISION" --device "$DEVICE" \
  --video ./clip.mp4 --video-frames 8 \
  --prompt 'List the visible events in chronological order.' --max-new-tokens 96
```

For chat history, pass `--conversation chat.json` in place of `--prompt` and standalone media flags. The JSON file holds a list of alternating user and assistant turns, ending with a user turn. Relative media paths resolve from the JSON file's directory.

```json
[
  {"role":"user","text":"Read the column headers.","images":["page.png"]},
  {"role":"assistant","text":"The columns are Date and Amount."},
  {"role":"user","text":"What is the first visible value in Amount?"}
]
```

The runtime returns structured JSON with generated-only `text`, input and output token counts, model type, elapsed time by phase and runtime metadata. Python callers can load a checkpoint once and reuse it serially.

```python
from pg_llava import LlavaRuntime, RuntimeConfig

runtime = LlavaRuntime.load(RuntimeConfig(
    model="/opt/models/onevision-0.5b", device="npu:0", offline=True,
))
result = runtime.generate("What text is visible?", images=["page.png"], max_new_tokens=64)
print(result.text)
```

## Qualification and performance

Use identical checkpoint, assets, prompt, generation limit and precision when comparing backends. The benchmark serially repeats a request and reports preprocessing plus device transfer, synchronized generation, end-to-end wall time, and aggregate generated tokens per generation second. Generation time includes prefill and decoding. Load time and warmup requests are excluded from latency percentiles. This is a steady-state serial reference and does not measure TTFT, batched throughput or service-level latency.

```bash
python -m pg_llava benchmark --model "$MODEL" --revision "$REVISION" --device "$DEVICE" \
  --image ./page.png --prompt 'List the visible table headers.' \
  --max-new-tokens 64 --warmups 2 --runs 20 > onevision-profile.json
```

For a card sign-off, keep the probe output, model revision or verified local snapshot identity, card SKU, stack versions, source fixture IDs, inference results, peak device memory observed on the host, and the benchmark JSON. Check both accepted and rejected requests. Compare exact expected outputs on synthetic fixtures and evaluate OCR, table cells and video ordering against reviewed labels before claiming task quality. Record CPU, Ascend and CUDA evidence separately.

The [vLLM Ascend model guide](https://docs.vllm.ai/projects/ascend/en/v0.27.1rc/tutorials/models/LLaVA-OneVision-Qwen2-0.5B-OV.html) also documents deployment of this checkpoint on one Atlas A2. That is a separately maintained serving backend and can serve as a hardware/model control during qualification.

## Implementation choices and limits

- Device selection is explicit. The runtime does a numeric preflight, places parameters, buffers and input tensors on the selected device, preserves IDs and geometry as integer tensors, and checks the output tensor's device. It has no automatic CPU or GPU fallback.
- Precision defaults to FP16 on accelerators and FP32 on CPU. Eager attention is the initial compatibility profile. Try `--attention sdpa` or `--precision bfloat16` only as a separate hardware qualification profile. Performance depends on installed kernels, precision, prompt length and vision token count.
- Media decoding and chat formatting run on the host. OneVision sees images grouped by conversation. Its video input receives time-ordered sampled frames from a local MP4 or MOV. The model does not process audio. Limits cover local byte size, image pixels, video duration, sampled frames and context size. Sampled video can miss events between frames.
- Inputs are local still PNG, JPEG and WebP, or a local video for OneVision. This runtime is a single-process worker and exposes no network listener or public upload endpoint. For untrusted media, run decoding in a sandboxed subprocess with resource limits and no network access. The in-process media limits do not provide isolation.
- The new path covers single-device inference and profiling. The optional third-party `flash-attn` package, CUDA bitsandbytes, distributed execution, training and quantization are outside its scope. It preserves the upstream implementation and selects native Transformers model classes for the deployment path.
- The generated text is a model prediction. For documents or decisions, validate expected structure and ground fields against approved evidence.

### CPU smoke observations

The [CPU evidence record](CPU_SMOKE_EVIDENCE.md) includes raw outputs and strict scores for image counting, OCR and table counterfactuals and a reproducible short-video command.

The public 0.5B OneVision checkpoint at the revision above was exercised with torch 2.8.0+cpu and Transformers 4.57.6. The model answered `Red` for a synthetic red-square image and correctly carried the image into a later chat turn. Given two separate red and blue square images, the model reported both colors in order. On a two-second synthetic MP4 going from red to blue, the native video branch generated both colors in the correct order. These are command and model integration checks on simple fixtures. They do not establish real-world quality or accelerator performance.

# PG LLaVA runtime

PG maintains this standalone runtime for Hugging Face-format LLaVA, LLaVA-NeXT, and LLaVA-OneVision checkpoints. It provides a local inference CLI, device preflight, and serial benchmarking. The application can select Huawei Ascend through TorchNPU, NVIDIA CUDA through PyTorch, or CPU.

## Install

Download a wheel from the [GitHub releases page](https://github.com/PureGammaChris/llava-pg/releases). Install the PyTorch and torchvision builds for your device first. On Ascend, follow the [device setup guide](https://github.com/PureGammaChris/llava-pg/blob/main/docs/ASCEND_RUNTIME.md) to select a matching driver, firmware, CANN, and TorchNPU stack. Vendor libraries and checkpoints are supplied separately.

```bash
python -m pip install './pg_llava_runtime-0.1.0-py3-none-any.whl[model,video]'
pg-llava --version
pg-llava probe --device cpu
```

The `model` extra adds the Transformers inference dependencies. The `video` extra adds local video decoding for OneVision. Use `npu:0` or `cuda:0` after configuring the corresponding stack.

```bash
pg-llava infer --device npu:0 --offline --model /models/onevision-0.5b \
  --image page.png --prompt 'What text is visible?' --max-new-tokens 64
```

The [repository](https://github.com/PureGammaChris/llava-pg) also contains multipage document extraction, human review, and visual evaluation tools. Use the full release source archive or tagged checkout for those tools. The separate, upstream-compatible `llava` distribution uses its original dependencies and version numbering.

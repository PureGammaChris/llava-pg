"""Device selection and a real arithmetic preflight."""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from dataclasses import dataclass
from typing import Any, Mapping


class DeviceError(RuntimeError):
    """The selected device cannot run the requested configuration."""


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class DeviceContext:
    torch: Any
    device: Any
    dtype: Any
    dtype_name: str
    accelerator: Any | None

    def synchronize(self) -> None:
        if self.accelerator is not None:
            self.accelerator.synchronize(self.device)

    def place_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        def place(item: Any) -> Any:
            if self.torch.is_tensor(item):
                if item.is_floating_point():
                    return item.to(device=self.device, dtype=self.dtype)
                return item.to(device=self.device)
            if isinstance(item, list):
                return [place(value) for value in item]
            if isinstance(item, tuple):
                return tuple(place(value) for value in item)
            if isinstance(item, dict):
                return {key: place(value) for key, value in item.items()}
            return item

        return {key: place(value) for key, value in inputs.items()}


def select_device(name: str, precision: str = "auto") -> DeviceContext:
    if not re.fullmatch(r"(?:cpu|(?:npu|cuda):(?:0|[1-9][0-9]{0,3}))", name):
        raise ValueError("device must be cpu, npu:<index> or cuda:<index>")
    kind, _, index = name.partition(":")
    dtype_name = ("float32" if kind == "cpu" else "float16") if precision == "auto" else precision
    if dtype_name not in {"float32", "float16", "bfloat16"}:
        raise ValueError("precision must be auto, float32, float16 or bfloat16")
    if kind == "cpu" and dtype_name != "float32":
        raise ValueError("CPU reference runs require float32")
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError) as exc:
        raise DeviceError("PyTorch could not be loaded. Install the build for the chosen device.") from exc

    accelerator = None
    try:
        if kind == "npu":
            # Explicit import registers the NPU device on older TorchNPU releases.
            importlib.import_module("torch_npu")
            accelerator = torch.npu
        elif kind == "cuda":
            accelerator = torch.cuda
        if accelerator is not None:
            if not accelerator.is_available() or int(index) >= accelerator.device_count():
                raise DeviceError(f"{name} is unavailable or its visible index is out of range")
        device = torch.device(name)
        if accelerator is not None:
            accelerator.set_device(device)
    except DeviceError:
        raise
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError) as exc:
        detail = "Check the Ascend driver, CANN environment and TorchNPU stack." if kind == "npu" else "Check the PyTorch build and accelerator driver."
        raise DeviceError(f"Could not initialize {name}. {detail}") from exc
    return DeviceContext(torch, device, getattr(torch, dtype_name), dtype_name, accelerator)


def probe_device(context: DeviceContext) -> dict[str, Any]:
    device = context.device
    try:
        with context.torch.inference_mode():
            values = context.torch.ones((4, 4), device=device, dtype=context.dtype)
            result = values @ values
            context.synchronize()
            if result.device != device or result[0, 0].item() != 4:
                raise DeviceError("matmul returned an unexpected result or device")
    except (RuntimeError, OSError, DeviceError) as exc:
        raise DeviceError(f"{device} failed the {context.dtype_name} arithmetic preflight: {exc}") from exc
    return {
        "device": str(device),
        "dtype": context.dtype_name,
        "torch": str(context.torch.__version__),
        "torch_npu": _package_version("torch-npu") if device.type == "npu" else None,
        "transformers": _package_version("transformers"),
        "device_name": context.accelerator.get_device_name(device) if context.accelerator else "CPU",
        "matmul_ok": True,
    }


def verify_model_placement(model: Any, context: DeviceContext) -> None:
    for collection in (model.named_parameters(), model.named_buffers()):
        for name, tensor in collection:
            if tensor.device != context.device:
                raise DeviceError(f"tensor {name} is on {tensor.device}; expected {context.device}")

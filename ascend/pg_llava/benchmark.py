"""Serial reference benchmark for repeatable, comparable runtime measurements."""

from __future__ import annotations

from math import ceil
from statistics import median
from typing import Any, Callable

from .runtime import Generation


def _latencies(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "median": median(ordered),
        "p95": ordered[ceil(len(ordered) * 0.95) - 1],
        "max": ordered[-1],
    }


def benchmark(
    generate: Callable[[], Generation], *, warmups: int, runs: int,
) -> dict[str, Any]:
    if type(warmups) is not int or not 0 <= warmups <= 20:
        raise ValueError("warmups must be between 0 and 20")
    if type(runs) is not int or not 1 <= runs <= 100:
        raise ValueError("runs must be between 1 and 100")
    for _ in range(warmups):
        generate()
    samples = [generate() for _ in range(runs)]
    seconds = sum(sample.generate_ms for sample in samples) / 1000
    return {
        "warmups": warmups,
        "runs": runs,
        "input_token_counts": [sample.input_tokens for sample in samples],
        "output_token_counts": [sample.output_tokens for sample in samples],
        "end_to_end_ms": _latencies([sample.end_to_end_ms for sample in samples]),
        "preprocess_and_transfer_ms": _latencies([sample.preprocess_ms for sample in samples]),
        "generate_ms": _latencies([sample.generate_ms for sample in samples]),
        "output_tokens_per_generate_second": (
            sum(sample.output_tokens for sample in samples) / seconds if seconds > 0 else None
        ),
    }

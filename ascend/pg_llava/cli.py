"""Command line for preflight, inference and serial profiling."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from time import perf_counter

from .benchmark import benchmark
from .device import probe_device, select_device
from .runtime import LlavaRuntime, RuntimeConfig, Turn

_MAX_CONVERSATION_FILE = 64 * 1024


def _version_label() -> str:
    try:
        return version("pg-llava-runtime")
    except PackageNotFoundError:
        return "uninstalled source"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pg-llava", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version_label()}")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--device", default="npu:0", help="npu:<index>, cuda:<index>, or cpu")
    shared.add_argument(
        "--precision", choices=("auto", "float16", "bfloat16", "float32"), default="auto",
    )

    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe", parents=[shared], help="run a device matmul smoke check")
    for action in ("infer", "benchmark"):
        command = commands.add_parser(action, parents=[shared])
        command.add_argument("--model", required=True, help="local checkpoint folder or Hugging Face model ID")
        command.add_argument("--revision", help="Hugging Face checkpoint commit SHA")
        command.add_argument("--offline", action="store_true", help="load local files only")
        command.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
        group = command.add_mutually_exclusive_group(required=True)
        group.add_argument("--prompt")
        group.add_argument("--conversation", type=Path, help="JSON array of alternating turns")
        media = command.add_mutually_exclusive_group()
        media.add_argument("--image", action="append", type=Path, help="local image, repeatable for OneVision")
        media.add_argument("--video", type=Path, help="short local MP4 or MOV for OneVision")
        command.add_argument("--video-frames", type=int, default=8)
        command.add_argument("--max-new-tokens", type=int, default=64)
        command.add_argument("--max-input-tokens", type=int, default=8192)
        if action == "benchmark":
            command.add_argument("--warmups", type=int, default=1)
            command.add_argument("--runs", type=int, default=5)
    return parser


def _chat_file(path: Path) -> list[Turn]:
    if not path.is_file():
        raise ValueError("conversation must be a regular local file")
    with path.open("rb") as source:
        raw = source.read(_MAX_CONVERSATION_FILE + 1)
    if len(raw) > _MAX_CONVERSATION_FILE:
        raise ValueError("conversation JSON exceeds 64 KiB")
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError("conversation must be a JSON array of turns")
    turns = []
    for item in payload:
        if (
            not isinstance(item, dict)
            or not {"role", "text"} <= item.keys()
            or item.keys() - {"role", "text", "images", "video"}
        ):
            raise ValueError("each turn requires role and text, with optional images or video")
        images = item.get("images", [])
        video = item.get("video")
        if not isinstance(images, list) or any(not isinstance(value, str) for value in images):
            raise ValueError("turn images must be an array of local path strings")
        if video is not None and not isinstance(video, str):
            raise ValueError("turn video must be a local path string")
        turns.append(Turn(
            role=item["role"],
            text=item["text"],
            images=tuple(path.parent / value for value in images),
            video=(path.parent / video) if video is not None else None,
        ))
    return turns


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command != "probe":
        if args.conversation and (args.image or args.video):
            parser.error("put media inside the conversation JSON when using --conversation")
        if not 1 <= args.max_new_tokens <= 512:
            parser.error("--max-new-tokens must be between 1 and 512")
        if not 1 <= args.video_frames <= 16:
            parser.error("--video-frames must be between 1 and 16")
        if args.command == "benchmark" and not (0 <= args.warmups <= 20 and 1 <= args.runs <= 100):
            parser.error("--warmups must be between 0 and 20 and --runs must be between 1 and 100")
    try:
        if args.command == "probe":
            response = probe_device(select_device(args.device, args.precision))
        else:
            turns = (
                _chat_file(args.conversation) if args.conversation
                else [Turn("user", args.prompt, args.image or (), args.video)]
            )
            config = RuntimeConfig(
                model=args.model, device=args.device, precision=args.precision, revision=args.revision,
                offline=args.offline, attention=args.attention, max_input_tokens=args.max_input_tokens,
            )
            start = perf_counter()
            runtime = LlavaRuntime.load(config)
            load_ms = (perf_counter() - start) * 1000

            def generate():
                return runtime.chat(
                    turns, video_frames=args.video_frames, max_new_tokens=args.max_new_tokens,
                )

            if args.command == "infer":
                response = {**asdict(generate()), "runtime": runtime.metadata, "load_ms": load_ms}
            else:
                response = {
                    **benchmark(generate, warmups=args.warmups, runs=args.runs),
                    "runtime": runtime.metadata, "load_ms": load_ms,
                }
    except (ValueError, OSError, RuntimeError, ImportError, TypeError) as exc:
        print(f"pg-llava: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(response, ensure_ascii=False, allow_nan=False))
    return 0

"""Local media loading with explicit resource bounds."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from struct import Struct
from typing import Iterator, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 12_000_000
MAX_TOTAL_IMAGE_PIXELS = 24_000_000
MAX_VIDEO_BYTES = 64 * 1024 * 1024
MAX_VIDEO_FRAME_PIXELS = 2_100_000
MAX_VIDEO_SECONDS = 30
MAX_SOURCE_FRAMES = 900
MAX_VIDEO_FRAMES = 16
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
_DISPLAY_MATRIX = Struct("=9i")
_DISPLAY_QUARTER_TURNS = {
    (0, -65536, 65536, 0): 1,
    (-65536, 0, 0, -65536): 2,
    (0, 65536, -65536, 0): 3,
}


def _local_file(value: str | Path, limit: int) -> Path:
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"media path is not a regular local file: {path}")
    if path.stat().st_size > limit:
        raise ValueError(f"media exceeds {limit} bytes: {path.name}")
    return path


@contextmanager
def read_images(values: Sequence[str | Path]) -> Iterator[list[Image.Image]]:
    with ExitStack() as stack:
        result: list[Image.Image] = []
        pixel_count = 0
        for value in values:
            path = _local_file(value, MAX_IMAGE_BYTES)
            try:
                with Image.open(path, formats=IMAGE_FORMATS) as candidate:
                    pixels = candidate.width * candidate.height
                    pixel_count += pixels
                    if pixels > MAX_IMAGE_PIXELS or pixel_count > MAX_TOTAL_IMAGE_PIXELS:
                        raise ValueError("image pixel budget exceeded")
                    if getattr(candidate, "is_animated", False):
                        raise ValueError("animated images must be converted to still images")
                    with ImageOps.exif_transpose(candidate) as normalized:
                        if "A" in normalized.getbands() or "transparency" in normalized.info:
                            # Match the white background used for document rasters.
                            with normalized.convert("RGBA") as rgba, rgba.getchannel("A") as alpha:
                                rgb = Image.new("RGB", normalized.size, "white")
                                stack.callback(rgb.close)
                                rgb.paste(rgba, mask=alpha)
                        else:
                            rgb = normalized.convert("RGB")
                            stack.callback(rgb.close)
                        result.append(rgb)
            except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
                raise ValueError(f"unable to decode local image {path.name}") from exc
        yield result


def _displayed_frame_rgb(frame):
    rgb = frame.to_ndarray(format="rgb24")
    matrix = frame.side_data.get("DISPLAYMATRIX")
    if matrix is None or matrix.buffer_size != _DISPLAY_MATRIX.size:
        return rgb
    # PyAV 13 and 14 expose the FFmpeg side data without a rotation property.
    # The 16.16 linear coefficients describe a counterclockwise quarter turn.
    a, b, u, c, d, v, _, _, w = _DISPLAY_MATRIX.unpack(matrix)
    turns = _DISPLAY_QUARTER_TURNS.get((a, b, c, d))
    if turns is None or (u, v, w) != (0, 0, 1 << 30):
        return rgb
    import numpy as np

    return np.ascontiguousarray(np.rot90(rgb, turns))


def decode_video(value: str | Path, frame_count: int) -> list:
    """Sample a short MP4/MOV evenly and apply quarter-turn display rotation."""
    if type(frame_count) is not int or not 1 <= frame_count <= MAX_VIDEO_FRAMES:
        raise ValueError(f"video_frames must be between 1 and {MAX_VIDEO_FRAMES}")
    path = _local_file(value, MAX_VIDEO_BYTES)
    if path.suffix.lower() not in {".mp4", ".mov"}:
        raise ValueError("video input must be a local MP4 or MOV")
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("install the package's video extra before using --video") from exc

    sampled = []
    last = None
    try:
        # Pass an opened file to disable FFmpeg URL/protocol handling at the entry point.
        with path.open("rb") as raw, av.open(raw, format="mov", mode="r", options={"enable_drefs": "0"}) as container:
            if not container.streams.video:
                raise ValueError("video input contains no video stream")
            stream = container.streams.video[0]
            if not stream.time_base or stream.duration is None:
                raise ValueError("video stream must report its duration")
            duration = stream.duration * stream.time_base
            if not 0 < duration <= MAX_VIDEO_SECONDS:
                raise ValueError(f"video must be at most {MAX_VIDEO_SECONDS} seconds")
            if not 0 < stream.width * stream.height <= MAX_VIDEO_FRAME_PIXELS:
                raise ValueError("video frame pixel budget exceeded")
            stream.codec_context.thread_count = 1
            marks = [index * duration / frame_count for index in range(frame_count)]
            origin = None
            previous_time = 0
            geometry = None
            for index, frame in enumerate(container.decode(stream)):
                if index >= MAX_SOURCE_FRAMES:
                    raise ValueError(f"video exceeds {MAX_SOURCE_FRAMES} decoded frames")
                if not 0 < frame.width * frame.height <= MAX_VIDEO_FRAME_PIXELS:
                    raise ValueError("video frame pixel budget exceeded")
                if geometry is None:
                    geometry = (frame.width, frame.height)
                elif geometry != (frame.width, frame.height):
                    raise ValueError("video frame geometry changed during decoding")
                if frame.pts is None or not frame.time_base:
                    raise ValueError("video frame lacks a presentation timestamp")
                timestamp = frame.pts * frame.time_base
                if origin is None:
                    origin = timestamp
                relative_time = timestamp - origin
                if not previous_time <= relative_time <= MAX_VIDEO_SECONDS:
                    raise ValueError("video timestamp is out of order or outside the supported timeline")
                # The preceding frame is displayed up to the current timestamp.
                if (
                    last is not None and len(sampled) < len(marks)
                    and marks[len(sampled)] < relative_time
                ):
                    array = _displayed_frame_rgb(last)
                    while len(sampled) < len(marks) and marks[len(sampled)] < relative_time:
                        sampled.append(array)
                last, previous_time = frame, relative_time
            if last is None:
                raise ValueError("video contains no decoded frames")
            if len(sampled) < frame_count:
                sampled.extend([_displayed_frame_rgb(last)] * (frame_count - len(sampled)))
            if any(frame.shape != sampled[0].shape for frame in sampled[1:]):
                raise ValueError("video frame display geometry changed during decoding")
    except (av.error.FFmpegError, OSError) as exc:
        raise ValueError(f"unable to decode local video {path.name}") from exc
    return sampled

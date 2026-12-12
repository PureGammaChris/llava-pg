from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

MAX_DIMENSION = 8192


@dataclass(frozen=True)
class Limits:
    dpi: int = 144
    max_pages: int = 12
    max_megapixels: int = 8
    total_megapixels: int = 32
    max_mib: int = 32

    def __post_init__(self) -> None:
        fields = ((self.dpi, 72, 300), (self.max_pages, 1, 50),
                  (self.max_megapixels, 1, 32), (self.total_megapixels, 1, 128),
                  (self.max_mib, 1, 128))
        if any(type(value) is not int or not low <= value <= high for value, low, high in fields):
            raise ValueError("document limit lies outside its allowed range")


class PixelBudget:
    def __init__(self, limits: Limits):
        self.limits = limits
        self.used = 0

    def add(self, width: int, height: int) -> None:
        if not (0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION):
            raise ValueError(f"page dimensions are out of range: {width}x{height}")
        pixels = width * height
        if pixels > self.limits.max_megapixels * 1_000_000:
            raise ValueError(f"page exceeds the per-page pixel budget: {width}x{height}")
        if self.used + pixels > self.limits.total_megapixels * 1_000_000:
            raise ValueError("document exceeds the total pixel budget")
        self.used += pixels


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_source(source: Path, max_mib: int) -> bytes:
    if not source.is_file():
        raise ValueError("the input must be a local regular file")
    limit = max_mib * 1024 * 1024
    with source.open("rb") as handle:
        data = handle.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("the document is empty or exceeds the input byte limit")
    return data


def write_page(image, stage: Path, page_number: int) -> dict:
    from PIL import Image

    # Recreate the image from pixels to omit EXIF, ICC, text chunks and file metadata.
    with Image.new("RGB", image.size, "white") as clean:
        if "A" in image.getbands() or "transparency" in image.info:
            with image.convert("RGBA") as rgba:
                with rgba.getchannel("A") as alpha:
                    clean.paste(rgba, mask=alpha)
        else:
            with image.convert("RGB") as rgb:
                clean.paste(rgb)
        filename = f"page-{page_number:04d}.png"
        output = stage / filename
        clean.save(output, format="PNG", compress_level=6)
        with output.open("rb") as handle:
            encoded_digest = hashlib.file_digest(handle, "sha256").hexdigest()
        return {"page": page_number, "image": filename, "width": clean.width,
                "height": clean.height, "sha256": encoded_digest,
                "rgb_sha256": digest(clean.tobytes())}


def prepare(source: Path, destination: Path, limits: Limits = Limits()) -> dict:
    """Publish a complete PNG/manifest bundle in a new directory on success."""
    from PIL import Image, ImageOps

    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("destination already exists")
    data = read_source(source, limits.max_mib)
    stage = Path(tempfile.mkdtemp(prefix=".pg-doc-", dir=destination.parent))
    budget = PixelBudget(limits)
    pages = []
    try:
        if data.startswith(b"%PDF-"):
            import pypdfium2 as pdfium

            renderer = {"type": "pdfium", "pypdfium2": version("pypdfium2"),
                        "pdfium": str(pdfium.PDFIUM_INFO), "pillow": version("Pillow"),
                        "dpi": limits.dpi}
            scale = limits.dpi / 72
            with pdfium.PdfDocument(data) as pdf:
                if pdf.get_formtype() == pdfium.raw.FORMTYPE_ACRO_FORM:
                    # Initialize static form drawing before loading any pages.
                    forms = pdfium.raw.FPDF_FORMFILLINFO(version=2, xfa_disabled=True)
                    pdf.init_forms(forms)
                if not 1 <= len(pdf) <= limits.max_pages:
                    raise ValueError("PDF page count is outside the allowed range")
                for index in range(len(pdf)):
                    page = pdf[index]
                    try:
                        width, height = page.get_size()
                        if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
                            raise ValueError("invalid PDF page geometry")
                        expected = (math.ceil(width * scale), math.ceil(height * scale))
                        budget.add(*expected)
                        bitmap = page.render(scale=scale)
                        try:
                            with bitmap.to_pil() as image:
                                if image.size != expected:
                                    raise ValueError("PDF raster does not match the budgeted geometry")
                                pages.append(write_page(image, stage, index + 1))
                        finally:
                            bitmap.close()
                    finally:
                        page.close()
            media_type = "application/pdf"
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
                    if getattr(image, "n_frames", 1) != 1:
                        raise ValueError("animated or multi-frame images are not accepted")
                    budget.add(*image.size)
                    media_type = Image.MIME[image.format]
                    with ImageOps.exif_transpose(image) as oriented:
                        pages.append(write_page(oriented, stage, 1))
            renderer = {"type": "pillow", "pillow": version("Pillow")}
        manifest = {"schema_version": 1, "source": {"sha256": digest(data), "media_type": media_type},
                    "renderer": renderer, "pages": pages}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
        if destination.exists() or destination.is_symlink():
            raise ValueError("destination already exists")
        os.rename(stage, destination)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)

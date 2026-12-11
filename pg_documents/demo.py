"""Generate a synthetic Chinese raster PDF and a separate reference JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_sample(directory: Path, font_path: Path, font_index: int = 0) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), 27, index=font_index)
    title_font = ImageFont.truetype(str(font_path), 37, index=font_index)
    directory.mkdir()
    reference = {"page": 1, "fields": {"document_id": "甲-002", "amount": "¥1,200.00"},
                 "tables": [{"columns": ["批次", "数量"], "rows": [["甲", "12"], ["乙", "8"]]}]}
    with Image.new("RGB", (680, 440), "#faf8f2") as image:
        draw = ImageDraw.Draw(image)
        draw.text((40, 30), "合成验收单", font=title_font, fill="black")
        draw.text((40, 108), "编号：甲-002", font=font, fill="black")
        draw.text((40, 153), "金额：¥1,200.00", font=font, fill="black")
        columns = reference["tables"][0]["columns"]
        rows = reference["tables"][0]["rows"]
        for i, row in enumerate([columns, *rows]):
            for j, value in enumerate(row):
                left, top = 40 + j * 220, 226 + i * 54
                draw.rectangle((left, top, left + 220, top + 54), outline="black", width=2)
                draw.text((left + 14, top + 8), value, font=font, fill="black")
        image.save(directory / "synthetic-scan.pdf")
    (directory / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--font", type=Path, required=True, help="local font with Simplified Chinese glyphs")
    parser.add_argument("--font-index", type=int, default=0)
    args = parser.parse_args()
    make_sample(args.directory, args.font, args.font_index)


if __name__ == "__main__":
    main()

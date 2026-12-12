import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from pg_documents.contract import parse, prompt, score
from pg_documents.intake import Limits, prepare


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_png_has_canonical_pixels_and_no_metadata(self):
        path = self.root / "private-filename.png"
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("comment", "private metadata")
        with Image.new("RGBA", (2, 2), (0, 0, 0, 0)) as image:
            image.putpixel((1, 0), (20, 40, 60, 255))
            image.save(path, pnginfo=metadata)
        bundle = self.root / "bundle"
        result = prepare(path, bundle)
        manifest = (bundle / "manifest.json").read_text()
        self.assertEqual(json.loads(manifest), result)
        self.assertNotIn("private", manifest)
        self.assertEqual(result["source"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        artifact = bundle / result["pages"][0]["image"]
        self.assertEqual(result["pages"][0]["sha256"], hashlib.sha256(artifact.read_bytes()).hexdigest())
        with Image.open(artifact) as image:
            self.assertEqual(image.info, {})
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((1, 0)), (20, 40, 60))
            self.assertEqual(result["pages"][0]["rgb_sha256"], hashlib.sha256(image.tobytes()).hexdigest())
        with self.assertRaisesRegex(ValueError, "destination already exists"):
            prepare(path, bundle)

    def test_grayscale_png_alpha_is_composited_on_white(self):
        path = self.root / "grayscale-alpha.png"
        with Image.new("LA", (3, 1)) as image:
            image.putpixel((0, 0), (0, 0))
            image.putpixel((1, 0), (0, 128))
            image.putpixel((2, 0), (42, 255))
            image.save(path)

        bundle = self.root / "grayscale"
        result = prepare(path, bundle)
        with Image.open(bundle / result["pages"][0]["image"]) as raster:
            self.assertEqual(raster.mode, "RGB")
            self.assertEqual([raster.getpixel((x, 0)) for x in range(3)], [
                (255, 255, 255), (127, 127, 127), (42, 42, 42),
            ])

    def test_exif_orientation_applied_then_removed(self):
        path = self.root / "rotated.jpg"
        with Image.new("RGB", (12, 5), "black") as image:
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, exif=exif)
        result = prepare(path, self.root / "rotated")
        self.assertEqual((result["pages"][0]["width"], result["pages"][0]["height"]), (5, 12))
        with Image.open(self.root / "rotated" / "page-0001.png") as image:
            self.assertEqual(len(image.getexif()), 0)

    def test_pdf_render_and_limit_failure_are_transactional(self):
        source = self.root / "scanned.pdf"
        with Image.new("RGB", (800, 600), "white") as first, Image.new("RGB", (800, 600), "black") as second:
            first.save(source, save_all=True, append_images=[second])
        output = self.root / "raster"
        result = prepare(source, output, Limits(dpi=72))
        self.assertEqual([page["page"] for page in result["pages"]], [1, 2])
        self.assertEqual(result["pages"][0]["width"], 800)
        self.assertEqual(result["source"]["media_type"], "application/pdf")
        with self.assertRaisesRegex(ValueError, "total pixel budget"):
            prepare(source, self.root / "too-many-pixels", Limits(dpi=82, total_megapixels=1))
        with self.assertRaisesRegex(ValueError, "page count"):
            prepare(source, self.root / "too-many-pages", Limits(max_pages=1))
        self.assertEqual(sorted(x.name for x in self.root.iterdir()), ["raster", "scanned.pdf"])

    def test_pdf_raster_preserves_filled_form_text(self):
        # The filled widget has no appearance stream. A PDF viewer paints its
        # stored field value through the document's form environment.
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] /NeedAppearances true "
            b"/DR << /Font << /Helv 4 0 R >> >> /DA (/Helv 14 Tf 0 g) >> >>",
            b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Resources << >> /Annots [5 0 R] >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (Invoice) /V (1234) "
            b"/Rect [20 35 180 65] /P 3 0 R /F 4 /DA (/Helv 14 Tf 0 g) >>",
        ]
        contents = bytearray(b"%PDF-1.7\n")
        index = [b"0000000000 65535 f \n"]
        for number, obj in enumerate(objects, 1):
            index.append(f"{len(contents):010d} 00000 n \n".encode("ascii"))
            contents.extend(f"{number} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
        xref = len(contents)
        contents.extend(f"xref\n0 {len(index)}\n".encode("ascii") + b"".join(index))
        contents.extend(f"trailer\n<< /Root 1 0 R /Size {len(index)} >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
        source = self.root / "filled-form.pdf"
        source.write_bytes(contents)

        bundle = self.root / "raster"
        result = prepare(source, bundle, Limits(dpi=72))
        with Image.open(bundle / result["pages"][0]["image"]) as raster:
            self.assertEqual(raster.size, (200, 100))
            self.assertEqual(raster.getpixel((0, 0)), (255, 255, 255))
            with raster.crop((20, 35, 180, 65)) as field:
                self.assertLess(field.getextrema()[0][0], 64)

    def test_animated_png_rejected(self):
        path = self.root / "animated.png"
        with Image.new("RGB", (10, 10), "white") as first, Image.new("RGB", (10, 10), "black") as second:
            first.save(path, save_all=True, append_images=[second], duration=100)
        with self.assertRaisesRegex(ValueError, "multi-frame"):
            prepare(path, self.root / "animated")

    @unittest.skipUnless(shutil.which("fc-match"), "fontconfig unavailable")
    def test_synthetic_chinese_scan_acceptance(self):
        match = subprocess.check_output(["fc-match", "Noto Sans CJK SC", "-f", "%{family}\n%{file}\n%{index}"]
                                        , text=True).splitlines()
        if not match or "Noto Sans CJK SC" not in match[0]:
            self.skipTest("Noto Sans CJK SC is required for this sample")
        font = ImageFont.truetype(match[1], 36, index=int(match[2]))
        path = self.root / "synthetic.pdf"
        with Image.new("RGB", (500, 270), "white") as image:
            draw = ImageDraw.Draw(image)
            draw.text((35, 30), "测试凭证\n编号：甲-002\n金额：¥1,200.00", fill="black", font=font)
            image.save(path)
        result = prepare(path, self.root / "chinese", Limits(dpi=144))
        with Image.open(self.root / "chinese" / result["pages"][0]["image"]) as raster:
            self.assertLess(raster.getextrema()[0][0], 50)
            self.assertEqual(raster.size, (1000, 540))


class ContractTests(unittest.TestCase):
    def test_unicode_and_missing_fields(self):
        fields = ["document_id", "amount", "reviewer"]
        expected = {"page": 1, "fields": {"document_id": "甲-002", "amount": "¥1,200.00", "reviewer": None},
                    "tables": [{"columns": ["批次", "数量"], "rows": [["甲", "002"], ["乙", None]]}]}
        actual = {**expected, "fields": {**expected["fields"], "document_id": "甲-003", "reviewer": "乙"}}
        actual = parse(json.dumps(actual), fields, 1)
        metrics = score(actual, expected)
        self.assertEqual(metrics["field_exact"], 1)
        self.assertEqual(metrics["field_character_edits"], 2)
        self.assertAlmostEqual(metrics["field_cer"], 2 / 14)
        self.assertEqual(metrics["unexpected_non_null_fields"], 1)
        self.assertTrue(metrics["tables_exact"])
        self.assertIn("document_id", prompt(fields, 1))

    def test_fails_on_duplicates_code_fences_and_invalid_table_shapes(self):
        for response in [
            '{"page":1,"fields":{"doc":"x","doc":"y"},"tables":[]}',
            '```json\n{"page":1,"fields":{"doc":"x"},"tables":[]}\n```',
            '{"page":true,"fields":{"doc":"x"},"tables":[]}',
            '{"page":1,"fields":{"doc":55},"tables":[]}',
            '{"page":1,"fields":{"doc":"x"},"tables":[{"columns":["A","B"],"rows":[["1"]]}]}',
        ]:
            with self.subTest(response=response):
                with self.assertRaises(ValueError):
                    parse(response, ["doc"], 1)

    def test_cli_does_not_echo_extracted_content(self):
        with tempfile.TemporaryDirectory() as directory:
            response = Path(directory) / "model.json"
            response.write_text('{"page":1,"fields":{"doc":"sample-private-text"},"tables":[]}', encoding="utf-8")
            run = subprocess.run([sys.executable, "-m", "pg_documents", "validate", str(response), "--page", "1",
                                  "--field", "doc"], check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(run.stdout), {"schema_valid": True})


if __name__ == "__main__":
    unittest.main()

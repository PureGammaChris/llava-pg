from base64 import b64decode
from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from pypdfium2 import PdfDocument

from pg_document_review.__main__ import main
from pg_document_review.review import read_json, resolve
from pg_document_review.second_read import second_read
from pg_document_workflow import ExtractionSpec, extract_document, write_report
from pg_documents.intake import Limits
from pg_llava import deepseek


class SecondReadTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.images = [self.root / "one.png", self.root / "two.jpg"]
        for path, color in zip(self.images, ("red", "green")):
            with Image.new("RGB", (64, 64), color) as image:
                image.save(path)
        self.report = self.root / "report.json"
        self.output = self.root / "result.json"
        self.args = ["second-read", "--report", str(self.report), "--output", str(self.output),
                     "--page", "2", "--source", str(self.images[1]), "--port", "8123"]
        self.original = self.extract(images=self.images)
        write_report(self.report, self.original)
        self.digest = sha256(self.report.read_bytes()).hexdigest()

    def extract(self, values=("ABC-001", "ABC-002"), **inputs):
        replies = iter("invalid" if value is None else json.dumps({
            "page": i, "fields": {"invoice": value, "agreed": "sensitive-value", "date": None}
        }) for i, value in enumerate(values, 1))
        backend = SimpleNamespace(generate=lambda *a, **k: SimpleNamespace(text=next(replies)))
        return extract_document(lambda: backend, spec=ExtractionSpec(("invoice", "agreed", "date")),
                                limits=Limits(dpi=96), **inputs)

    def reply(self, text):
        return {"text": text, "reported_model": deepseek.WEIGHTS, "latency_ms": 12.5}

    @patch.dict("os.environ", {"DEEPSEEK_API_KEY": "fixture"})
    @patch.object(deepseek.http.client, "HTTPConnection")
    def test_one_image_blind_read_and_private_output(self, conn):
        answer = '{"page":2,"fields":{"invoice":" ABC-002 ","date":null}}'
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps({
            "model": deepseek.WEIGHTS, "choices": [{"finish_reason": "stop", "message": {"content": answer}}]
        }).encode()
        self.assertEqual(main(self.args), 0)
        conn.assert_called_once_with("127.0.0.1", 8123, timeout=120)
        request = conn.return_value.request
        request.assert_called_once()
        _, _, data, headers = request.call_args.args
        self.assertNotIn("Authorization", headers)
        payload = json.loads(data)
        self.assertEqual(payload["model"], deepseek.WEIGHTS)
        prompt, image = payload["messages"][0]["content"]
        for excluded in ("ABC-002", "agreed", "sensitive-value", "two.jpg"):
            self.assertNotIn(excluded, prompt["text"])
        raster = b64decode(image["image_url"]["url"].split(",", 1)[1])
        result, _ = read_json(self.output)
        evidence = result["evidence"]
        self.assertEqual(evidence["raster_sha256"], sha256(raster).hexdigest())
        self.assertEqual((evidence["page"], evidence["source_index"], evidence["source_page"]), (2, 2, 1))
        self.assertEqual(result["report_sha256"], self.digest)
        self.assertEqual(result["response_sha256"], sha256(answer.encode()).hexdigest())
        self.assertTrue(result["requires_human_review"])
        self.assertEqual(result["fields"]["invoice"], {"comparison": "match", "value": " ABC-002 "})
        self.assertEqual(result["fields"]["date"]["comparison"], "both_null")
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
        self.assertEqual(sha256(self.report.read_bytes()).hexdigest(), self.digest)
        with self.assertRaises(ValueError):
            resolve(self.original, self.digest, result, "0" * 64)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_info:
            main(self.args)
        self.assertEqual(exit_info.exception.code, 2)
        request.assert_called_once()

    @patch.object(deepseek, "complete")
    def test_pdf_uses_original_dpi_and_one_based_page(self, complete):
        source = self.root / "document.pdf"
        with PdfDocument.new() as pdf:
            for width in (64, 96):
                pdf.new_page(width, 48).close()
            pdf.save(source)
        report = self.extract(pdf=source)

        def read(prompt, image, **options):
            with Image.open(image) as raster:
                self.assertEqual(raster.size, (128, 64))
            self.assertFalse(options["hosted"])
            return self.reply('{"page":2,"fields":{"invoice":"ABC-001","date":"June"}}')

        complete.side_effect = read
        result = second_read(report, self.digest, source=source, page=2)
        self.assertEqual(result["evidence"]["source_page"], 2)
        self.assertEqual(result["fields"]["invoice"]["comparison"], "different")
        self.assertEqual(result["fields"]["date"]["comparison"], "primary_null")
        self.assertFalse(complete.call_args.args[1].exists())

    @patch.object(deepseek, "complete")
    def test_wrong_source_page_or_raster_prevents_requests(self, complete):
        for page, image in ((0, 0), (3, 0), (2, 0)):
            with self.assertRaises(ValueError):
                second_read(self.original, self.digest, source=self.images[image], page=page)
        self.original["pages"][1]["raster"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "raster digest"):
            second_read(self.original, self.digest, source=self.images[1], page=2)
        del self.original["configuration"]["intake_limits"]
        with self.assertRaisesRegex(ValueError, "intake limits"):
            second_read(self.original, self.digest, source=self.images[1], page=2)
        complete.assert_not_called()

    @patch.object(deepseek, "complete")
    def test_no_second_request_for_agreed_fields(self, complete):
        reply = '{"page":1,"fields":{"invoice":"A"}}'
        backend = SimpleNamespace(generate=lambda *a, **k: SimpleNamespace(text=reply))
        report = extract_document(lambda: backend, spec=ExtractionSpec(("invoice",)), images=self.images[:1])
        with self.assertRaisesRegex(ValueError, "no fields"):
            second_read(report, self.digest, source=self.images[0], page=1)
        complete.assert_not_called()

    @patch.object(deepseek, "complete")
    def test_unread_is_distinct_from_null(self, complete):
        report = self.extract(values=("ABC-001", None), images=self.images)
        complete.return_value = self.reply('{"page":2,"fields":{"invoice":null,"agreed":"x","date":null}}')
        result = second_read(report, self.digest, source=self.images[1], page=2)
        self.assertEqual({x["comparison"] for x in result["fields"].values()}, {"primary_unread"})

    @patch.object(deepseek, "complete")
    def test_invalid_envelope_or_failed_call_never_publishes(self, complete):
        for text in ('{"page":1,"fields":{"invoice":"ABC-001","date":null}}',
                     '{"page":2,"fields":{"invoice":"a","invoice":"b","date":null}}',
                     '{"page":2,"fields":{"invoice":"x"}}',
                     '{"page":2,"fields":{"invoice":"x","date":null},"action":"accept"}'):
            complete.return_value = self.reply(text)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                main(self.args)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(self.output.exists())
        complete.side_effect = OSError("private details")
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            main(self.args)
        self.assertNotIn("private details", err.getvalue())
        self.assertFalse(self.output.exists())

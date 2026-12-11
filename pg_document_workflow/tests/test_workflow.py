from __future__ import annotations

import hashlib
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from pypdfium2 import PdfDocument

from pg_document_workflow import ExtractionSpec, extract_document, parse_table_plan, write_report
from pg_document_workflow.__main__ import main
from pg_document_workflow.contract import parse_page, response_payload
from pg_documents.intake import Limits


def answer(page, *, code=None, tables=None):
    payload = {"page": page, "fields": {"code": code}}
    if tables is not None:
        payload["tables"] = tables
    return payload


def table(columns=("Item", "Amount"), rows=(("A", "20"),)):
    return {"columns": list(columns), "rows": [list(row) for row in rows]}


def plan():
    return parse_table_plan(b'{"items":[{"page":1,"table":1},{"page":2,"table":1}]}')


class ContractTests(TestCase):
    def test_malformed_tables_do_not_discard_valid_fields(self):
        spec = ExtractionSpec(fields=("code",), tables=True)
        body = answer(2, code="0042", tables=[table(rows=(("wrong width",),))])
        parsed = parse_page(json.dumps(body), spec, 2)
        self.assertEqual(parsed["fields"], {"status": "ok", "values": {"code": "0042"}})
        self.assertEqual(parsed["tables"], {"status": "error", "code": "invalid_tables"})

    def test_missing_fields_do_not_discard_valid_tables(self):
        spec = ExtractionSpec(fields=("code",), tables=True)
        parsed = parse_page('{"page":1,"tables":[]}', spec, 1)
        self.assertEqual(parsed["fields"], {"status": "error", "code": "missing_section"})
        self.assertEqual(parsed["tables"], {"status": "ok", "values": []})

    def test_blank_field_is_not_an_observed_value(self):
        spec = ExtractionSpec(fields=("code",))
        parsed = parse_page('{"page":1,"fields":{"code":"  "}}', spec, 1)
        self.assertEqual(parsed["fields"], {"status": "error", "code": "invalid_fields"})

    def test_bad_envelope_cannot_change_page_attribution(self):
        spec = ExtractionSpec(fields=("code",), tables=True)
        cases = (
            ('{"page": 2, "fields":{"code":"wrong page"},"tables":[]}', "wrong_page"),
            ('{"page": true, "fields":{"code":"bool"},"tables":[]}', "wrong_page"),
            ('{"page": 1,"page": 2,"fields":{"code":"duplicate"},"tables":[]}', "invalid_json"),
            ('{"page": 1,"fields":{"code":"unexpected"},"tables":[],"command":"send"}', "invalid_envelope"),
            ('{"page": 1,"fields":{"code": NaN},"tables":[]}', "invalid_json"),
            ('{"page": 1,"fields": {"code":"x"},"tables":[]} trailing', "invalid_json"),
            ("x" * 80001, "response_too_large"),
            ('{"page": 1,"fields":{"code":"\ud800"},"tables":[]}', "invalid_response_text"),
        )
        for response, error in cases:
            with self.subTest(error=error, response=response[:60]):
                self.assertEqual(parse_page(response, spec, 1), {
                    "fields": {"status": "error", "code": error},
                    "tables": {"status": "error", "code": error},
                })

    def test_fence_compatibility_preserves_strict_json_contract(self):
        raw = ' ```JSON\r\n{"page":1,"fields":{"code":"中文"}}\r\n```  '
        self.assertEqual(response_payload(raw, allow_json_fence=False), (raw, "plain"))
        effective, transport = response_payload(raw, allow_json_fence=True)
        self.assertEqual(transport, "fenced_json")
        self.assertEqual(parse_page(effective, ExtractionSpec(fields=("code",)), 1)["fields"]["values"]["code"], "中文")
        for bad in (f"prefix\n{raw}", f"{raw}\nsuffix", '\n```\n{"page":1}\n```'):
            effective, transport = response_payload(bad, allow_json_fence=True)
            self.assertEqual((effective, transport), (bad, "plain"))

    def test_validate_spec_parameter_bounds(self):
        for kwargs in ({"fields": ("x", "x")}, {"fields": ("has spaces",)}, {"fields": "code"},
                       {"tables": True, "max_new_tokens": True}, {"tables": 1}, {}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ExtractionSpec(**kwargs)


class MergePlanTests(TestCase):
    def test_plan_uses_distinct_fragments_in_order(self):
        self.assertEqual(plan()[0].fragments[1].record(), {"page": 2, "table": 1})
        invalid = (
            b'{"a":[{"page":1,"table":1},{"page":1,"table":2}]}',
            b'{"a":[{"page":2,"table":1},{"page":1,"table":2}]}',
            b'{"a":[{"page":true,"table":1},{"page":3,"table":1}]}',
            b'{"a":[{"page":1,"table":1},{"page":2,"table":1}],"b":[{"page":1,"table":1},{"page":3,"table":1}]}',
            b'{"a":[],"a":[]}',
            b'{"invalid name":[{"page":1,"table":1},{"page":2,"table":1}]}',
        )
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_table_plan(payload)


class Fixture(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def image(self, name, color, size=(16, 16)):
        path = self.root / name
        with Image.new("RGB", size, color) as canvas:
            canvas.save(path)
        return path

    def pdf(self):
        path = self.root / "two-pages.pdf"
        with PdfDocument.new() as output:
            for width, height in ((64, 48), (32, 64)):
                page = output.new_page(width, height)
                page.close()
            output.save(path)
        return path

    def backend(self, *predictions):
        calls = []

        def generate(prompt, *, images, max_new_tokens):
            index = len(calls)
            with Image.open(images[0]) as raster:
                calls.append((prompt, raster.size, raster.getpixel((0, 0)), max_new_tokens))
            response = predictions[index]
            if isinstance(response, Exception):
                raise response
            if isinstance(response, SimpleNamespace):
                return response
            return SimpleNamespace(
                text=json.dumps(response, ensure_ascii=False), input_tokens=25, output_tokens=12,
            )

        backend = Mock(generate=Mock(side_effect=generate), metadata={
            "checkpoint": "/private/models/public-model", "device": "cpu", "model_type": "llava",
            "revision": None, "undocumented": "do not capture this key",
        })
        return Mock(return_value=backend), calls


class WorkflowTests(Fixture):
    def test_ordered_images_merge_normalized_fields_and_explicit_table(self):
        first = self.image("alphabetically-second.png", "red")
        second = self.image("alphabetically-first.jpg", "blue")
        loader, calls = self.backend(
            answer(1, code=" cafe\u0301 ", tables=[table()]),
            answer(2, code="café", tables=[table(columns=(" Item", "Amount "), rows=(("B", None),))]),
        )
        report = extract_document(
            loader, spec=ExtractionSpec(fields=("code",), tables=True), images=(first, second), table_joins=plan(),
        )
        loader.assert_called_once_with()
        self.assertEqual(report["status"], "complete")
        self.assertEqual([item["page"] for item in report["pages"]], [1, 2])
        self.assertEqual([item["source"]["page"] for item in report["pages"]], [1, 1])
        self.assertEqual([item["source"]["media_type"] for item in report["pages"]], ["image/png", "image/jpeg"])
        self.assertEqual(calls[0][2], (255, 0, 0))
        self.assertGreater(calls[1][2][2], 240)
        self.assertIn("Set page to 2.", calls[1][0])
        self.assertEqual(report["model"], {"checkpoint_name": "public-model", "device": "cpu", "model_type": "llava", "revision": None})
        self.assertNotIn("alphabetically", json.dumps(report))
        self.assertEqual(report["fields"]["code"], {
            "status": "observed", "value": " cafe\u0301 ",
            "candidates": [{"value": " cafe\u0301 ", "observations": [
                {"page": 1, "value": " cafe\u0301 "}, {"page": 2, "value": "café"},
            ]}],
            "reported_missing_pages": [], "unread_pages": [],
        })
        joined = report["table_joins"]["items"]
        self.assertEqual(joined["status"], "joined")
        self.assertEqual(joined["columns"], ["Item", "Amount"])
        self.assertEqual(joined["rows"], [
            {"page": 1, "table": 1, "row": 1, "values": ["A", "20"]},
            {"page": 2, "table": 1, "row": 1, "values": ["B", None]},
        ])
        self.assertEqual(report["pages"][0]["source"]["sha256"], hashlib.sha256(first.read_bytes()).hexdigest())
        self.assertNotIn("raw_text", report["pages"][0]["inference"])

    def test_conflict_preserves_candidates_and_blocks_header_mismatch(self):
        image = self.image("one.png", "white")
        loader, _ = self.backend(
            answer(1, code="001", tables=[table()]),
            answer(2, code="1", tables=[table(columns=("Amount", "Item"))]),
        )
        report = extract_document(
            loader, images=[image, image], spec=ExtractionSpec(fields=("code",), tables=True), table_joins=plan(),
        )
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["summary"]["field_conflicts"], ["code"])
        self.assertIsNone(report["fields"]["code"]["value"])
        self.assertEqual([item["value"] for item in report["fields"]["code"]["candidates"]], ["001", "1"])
        self.assertEqual(report["summary"]["table_join_errors"], ["items"])
        self.assertEqual(report["table_joins"]["items"], {
            "status": "conflict", "fragments": [{"page": 1, "table": 1}, {"page": 2, "table": 1}],
            "columns": None, "rows": [], "errors": [{"page": 2, "table": 1, "code": "header_mismatch"}],
        })
        self.assertEqual(report["pages"][1]["sections"]["tables"]["values"], [table(columns=("Amount", "Item"))])

    def test_two_page_pdf_renders_one_model_request_per_source_page(self):
        pdf = self.pdf()
        loader, calls = self.backend(answer(1, code="A"), answer(2, code="A"))
        report = extract_document(loader, pdf=pdf, spec=ExtractionSpec(fields=("code",)), limits=Limits(dpi=72))
        self.assertEqual(report["status"], "complete")
        self.assertEqual([(call[1]) for call in calls], [(64, 48), (32, 64)])
        self.assertEqual([row["source"]["page"] for row in report["pages"]], [1, 2])
        self.assertEqual([row["source"]["index"] for row in report["pages"]], [1, 1])
        self.assertEqual(len({row["source"]["sha256"] for row in report["pages"]}), 1)
        self.assertEqual(report["rendering"][0]["type"], "pdfium")

    def test_runtime_error_is_scoped_and_later_pages_still_execute(self):
        image = self.image("sample.png", "white")
        loader, calls = self.backend(
            RuntimeError("private absolute path /confidential"),
            answer(2, code=None, tables=[]),
        )
        report = extract_document(loader, images=[image, image], spec=ExtractionSpec(fields=("code",), tables=True))
        self.assertEqual(len(calls), 2)
        self.assertEqual(report["summary"]["pages_error"], 1)
        self.assertEqual(report["summary"]["pages_ok"], 1)
        self.assertEqual(report["pages"][0]["sections"]["fields"]["code"], "inference_failed")
        self.assertNotIn("private absolute path", json.dumps(report))
        self.assertEqual(report["fields"]["code"], {
            "status": "unknown", "value": None, "candidates": [], "reported_missing_pages": [2], "unread_pages": [1],
        })

    def test_fences_raw_hash_and_truncation_are_auditable(self):
        image = self.image("sample.png", "white")
        spec = ExtractionSpec(fields=("code",), include_raw=True, allow_json_fence=True, max_new_tokens=20)
        raw = '```json\n{"page":1,"fields":{"code":"A"}}\n```'
        truncated = '{"page":2,"fields":{"code":"A"}}'
        loader, _ = self.backend(SimpleNamespace(text=raw, output_tokens=12), SimpleNamespace(text=truncated, output_tokens=20))
        report = extract_document(loader, images=[image, image], spec=spec)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["fields"]["code"]["value"], "A")
        self.assertEqual(report["fields"]["code"]["unread_pages"], [2])
        self.assertEqual(report["pages"][0]["inference"]["raw_text"], raw)
        self.assertEqual(report["pages"][0]["inference"]["response_transport"], "fenced_json")
        self.assertEqual(report["pages"][0]["inference"]["response_sha256"], hashlib.sha256(raw.encode()).hexdigest())
        self.assertTrue(report["pages"][1]["inference"]["reached_token_limit"])
        self.assertEqual(report["pages"][1]["sections"]["fields"]["code"], "generation_truncated")

    def test_null_is_structurally_valid_and_missing_is_explicit(self):
        image = self.image("sample.png", "blue")
        loader, _ = self.backend(answer(1))
        report = extract_document(loader, images=[image], spec=ExtractionSpec(fields=("code",)))
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["fields"]["code"]["status"], "missing")
        self.assertEqual(report["fields"]["code"]["reported_missing_pages"], [1])

    def test_combined_pixel_and_byte_limits_precede_backend_loading(self):
        image = self.image("sample.png", "white", (900, 700))
        loader = Mock()
        with self.assertRaisesRegex(ValueError, "total pixel budget"):
            extract_document(loader, images=[image, image], spec=ExtractionSpec(tables=True), limits=Limits(total_megapixels=1))
        loader.assert_not_called()
        with image.open("ab") as source:
            source.write(b"x" * (600 * 1024))
        with self.assertRaisesRegex(ValueError, "combined byte budget"):
            extract_document(loader, images=[image, image], spec=ExtractionSpec(tables=True), limits=Limits(max_mib=1))
        loader.assert_not_called()

    def test_wrong_input_type_and_multiple_modes_fail_before_loading(self):
        image = self.image("sample.png", "white")
        loader = Mock()
        with self.assertRaisesRegex(ValueError, "requested PDF or raster"):
            extract_document(loader, pdf=image, spec=ExtractionSpec(tables=True))
        with self.assertRaisesRegex(ValueError, "either one PDF"):
            extract_document(loader, pdf=image, images=[image], spec=ExtractionSpec(tables=True))
        loader.assert_not_called()

    def test_incomplete_join_does_not_publish_partial_table(self):
        image = self.image("picture.png", "white")
        loader, _ = self.backend({"page": 1, "tables": [table()]})
        report = extract_document(loader, images=[image], spec=ExtractionSpec(tables=True), table_joins=plan())
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["table_joins"]["items"]["status"], "unavailable")
        self.assertEqual(report["table_joins"]["items"]["errors"], [{"code": "page_unavailable", "page": 2, "table": 1}])
        self.assertEqual(report["table_joins"]["items"]["rows"], [])


class CLITests(Fixture):
    def test_device_offline_handoff_and_failure_still_publish(self):
        image = self.image("sample.png", "blue")
        output = self.root / "report.json"
        model_class = Mock()
        model_class.load.return_value = self.backend(answer(1, code="decoded but missing tables"))[0]()
        config_class = Mock(return_value=object())
        stdout = io.StringIO()

        with patch.dict("sys.modules", {"pg_llava": SimpleNamespace(LlavaRuntime=model_class, RuntimeConfig=config_class)}):
            with redirect_stdout(stdout):
                rc = main([
                    "extract", "--model", str(self.root), "--image", str(image), "--field", "code", "--tables",
                    "--device", "npu:0", "--revision", "sha", "--output", str(output),
                ])
        self.assertEqual(rc, 1)
        config_class.assert_called_once_with(str(self.root), device="npu:0", precision="auto", offline=True, revision="sha")
        self.assertEqual(json.loads(stdout.getvalue())["pages_partial"], 1)
        body = json.loads(output.read_text())
        self.assertEqual(body["pages"][0]["sections"]["tables"], {"status": "error", "code": "missing_section"})
        if os.name == "posix":
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)

    def test_report_publication_never_overwrites_or_leaves_temporary_file(self):
        output = self.root / "report.json"
        write_report(output, {"status": "complete"})
        with self.assertRaises(FileExistsError):
            write_report(output, {"status": "new"})
        self.assertEqual(json.loads(output.read_text()), {"status": "complete"})
        with self.assertRaises(ValueError):
            write_report(self.root / "invalid.json", {"value": float("nan")})
        self.assertEqual([file.name for file in self.root.iterdir()], ["report.json"])

    def test_unavailable_checkpoint_is_invocation_failure_and_writes_nothing(self):
        output = self.root / "report.json"
        image = self.image("sample.png", "white")
        with redirect_stderr(io.StringIO()) as error:
            rc = main([
                "extract", "--model", str(self.root / "missing"), "--image", str(image),
                "--tables", "--output", str(output),
            ])
        self.assertEqual(rc, 2)
        self.assertFalse(output.exists())
        self.assertIn("local checkpoint directory", error.getvalue())

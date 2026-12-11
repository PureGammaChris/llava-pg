import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pg_document_review.review import extraction, make_queue, resolve
from pg_document_workflow.merge import merge_fields


def example(pages=({"id": "A-1", "amount": "3", "date": None}, {"id": "B-2", "amount": "3", "date": None})):
    fields = list(pages[0])
    rows = [
        {"page": page, "source": {"index": 1, "page": page, "sha256": "a" * 64, "media_type": "application/pdf"},
         "status": "ok" if vals is not None else "error", "inference": {"status": "ok"},
         "raster": {"sha256": str(page) * 64}, "sections": {"fields": {"status": "ok", "values": vals}
         if vals is not None else {"status": "error", "code": "invalid_json"}}}
        for page, vals in enumerate(pages, 1)
    ]
    return {"schema_version": 1, "status": "incomplete", "configuration": {"fields": fields, "tables": False},
            "pages": rows, "fields": merge_fields(rows, fields)}


DIGEST = "f" * 64


def decision(field="id", action="accept", value="B-2", page_ids=(2,)):
    return {"field": field, "action": action, "value": value, "reason": "Checked the original raster.",
            "evidence": [{"page": page, "raster_sha256": str(page) * 64} for page in page_ids]}


def signed(*rows):
    return {"schema_version": 1, "report_sha256": DIGEST, "reviewer": "qa-1", "decisions": list(rows)}


class DocumentReviewTests(unittest.TestCase):
    def test_resolves_conflict_without_rewriting_inference(self):
        model = example()
        unchanged = copy.deepcopy(model)
        queue = make_queue(model, DIGEST)
        self.assertEqual(set(queue["fields"]), {"id", "date"})
        self.assertEqual(set(make_queue(model, DIGEST, include_agreed=True)["fields"]), {"id", "date", "amount"})
        verdict = resolve(model, DIGEST, signed(decision(), decision("date", "absent", None, (1, 2))), DIGEST)
        self.assertEqual(model, unchanged)
        self.assertEqual(verdict["status"], "complete")
        self.assertEqual(verdict["fields"]["id"]["evidence"][0]["source_page"], 2)
        self.assertEqual(verdict["fields"]["amount"]["status"], "model_only")
        self.assertEqual(verdict["fields"]["date"]["status"], "reviewed_absent")

    def test_incomplete_only_becomes_ready_after_human_resolution(self):
        model = example(({"id": "A-1", "amount": "   "}, None))
        queue = make_queue(model, DIGEST)
        self.assertEqual(queue["fields"]["id"]["unread_pages"], [2])
        result = resolve(model, DIGEST, signed(decision("id", "correct", "A-2", (1,))), DIGEST)
        self.assertEqual(result["unresolved_fields"], ["amount"])
        self.assertEqual(result["fields"]["id"]["status"], "reviewed")
        model = example(({"id": "A-1", "amount": " "}, {"id": "A-1", "amount": " "}))
        self.assertEqual(list(make_queue(model, DIGEST)["fields"]), ["amount"])
        self.assertEqual(resolve(model, DIGEST, signed(), DIGEST, require_reviewed=True)["unresolved_fields"],
                         ["id", "amount"])

    def test_rejects_tampering_or_citing_the_wrong_page(self):
        model = example()
        with self.assertRaisesRegex(ValueError, "exact extraction report"):
            resolve(model, "0" * 64, signed(decision()), DIGEST)
        with self.assertRaisesRegex(ValueError, "exact value"):
            resolve(model, DIGEST, signed(decision(page_ids=(1,))), DIGEST)
        with self.assertRaisesRegex(ValueError, "every page"):
            resolve(model, DIGEST, signed(decision("date", "absent", None, (1,))), DIGEST)
        row = decision()
        row["evidence"][0]["raster_sha256"] = DIGEST
        with self.assertRaisesRegex(ValueError, "different raster"):
            resolve(model, DIGEST, signed(row), DIGEST)
        model["fields"]["id"]["candidates"][1]["observations"][0]["page"] = 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            extraction(model)

    def test_rejects_impossible_page_status_and_keeps_partial_table_scope(self):
        model = example()
        broken = copy.deepcopy(model)
        broken["pages"][0]["status"] = "error"
        broken["pages"][0]["inference"]["status"] = "error"
        with self.assertRaisesRegex(ValueError, "contradicts"):
            make_queue(broken, DIGEST)
        broken = copy.deepcopy(model)
        del broken["pages"][0]["sections"]["fields"]
        with self.assertRaisesRegex(ValueError, "missing or invalid"):
            make_queue(broken, DIGEST)
        broken = copy.deepcopy(model)
        broken["pages"][1]["source"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "single source"):
            make_queue(broken, DIGEST)
        model["configuration"]["tables"] = True
        for page in model["pages"]:
            page["status"] = "partial"
            page["sections"]["tables"] = {"status": "error", "code": "invalid_tables"}
        self.assertEqual(make_queue(model, DIGEST)["fields"]["id"]["status"], "conflict")

    def test_cli_receipted_and_private(self):
        with tempfile.TemporaryDirectory() as base:
            tmp = Path(base)
            report, queue, receipt, choices = (tmp / f"{n}.json" for n in ("report", "queue", "receipt", "choices"))
            raw = json.dumps(example()).encode()
            report.write_bytes(raw)
            client = [sys.executable, "-m", "pg_document_review"]
            subprocess.run([*client, "queue", "--report", str(report), "--output", str(queue)], check=True)
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(json.loads(queue.read_bytes())["report_sha256"], digest)
            self.assertEqual(queue.stat().st_mode & 0o777, 0o600)
            choices.write_text(json.dumps({**signed(decision()), "report_sha256": digest}), encoding="utf-8")
            args = [*client, "resolve", "--report", str(report), "--decisions", str(choices), "--output", str(receipt)]
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 1)
            self.assertEqual(json.loads(receipt.read_bytes())["unresolved_fields"], ["date"])
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)
            self.assertEqual(report.read_bytes(), raw)

    def test_actual_document_flow_with_local_responses(self):
        from types import SimpleNamespace
        from PIL import Image
        from pg_document_workflow.contract import ExtractionSpec
        from pg_document_workflow.workflow import extract_document

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            paths = [source / "first.png", source / "second.png"]
            for image, color in zip(paths, ("white", "black")):
                Image.new("RGB", (64, 64), color).save(image)
            replies = iter(['{"page":1,"fields":{"code":"001"}}', '{"page":2,"fields":{"code":"002"}}'])
            backend = SimpleNamespace(generate=lambda *_, **__: SimpleNamespace(text=next(replies)))
            report = extract_document(lambda: backend, spec=ExtractionSpec(("code",)), images=paths)
            queue = make_queue(report, DIGEST)
            self.assertEqual(queue["fields"]["code"]["status"], "conflict")
            row = decision("code", "accept", "002")
            row["evidence"][0]["raster_sha256"] = queue["pages"][1]["raster_sha256"]
            result = resolve(report, DIGEST, signed(row), DIGEST)
            self.assertEqual(result["fields"]["code"]["value"], "002")


if __name__ == "__main__":
    unittest.main()

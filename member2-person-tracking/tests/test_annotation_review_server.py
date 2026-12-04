from __future__ import annotations

import csv
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from scripts.annotation_review_server import (
    MANIFEST_FIELDS,
    ReviewHandler,
    ReviewStore,
    validate_label_text,
)


class ReviewFixtureMixin:
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.package = Path(self.temporary.name) / "review"
        (self.package / "images").mkdir(parents=True)
        (self.package / "labels").mkdir()
        Image.new("RGB", (40, 30), color="white").save(self.package / "images" / "review_0001.jpg")
        self.candidate_text = "0 0.500000 0.500000 0.250000 0.500000\n"
        (self.package / "labels" / "review_0001.txt").write_text(self.candidate_text, encoding="utf-8")
        with (self.package / "review_manifest.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerow(
                {
                    "review_id": "review_0001",
                    "source_image": "Cam1_frame.jpg",
                    "camera_group": "Cam1",
                    "person_boxes": "1",
                    "label_copy": "labels/review_0001.txt",
                    "overlay": "overlays/review_0001.jpg",
                    "review_status": "pending",
                    "reviewer": "",
                    "notes": "",
                }
            )
        self.store = ReviewStore(self.package)

    def tearDown(self) -> None:
        self.temporary.cleanup()


class ReviewStoreTests(ReviewFixtureMixin, unittest.TestCase):
    def write_audit(self) -> None:
        audit_record = {
            "review_id": "review_0001",
            "camera_group": "Cam1",
            "manual_status": "PENDING",
            "annotation_count": 1,
            "ai_prediction_count": 3,
            "matched_count": 1,
            "matches": [{"annotation_index": 0, "prediction_index": 0, "iou": 1.0, "confidence": 0.9}],
            "possible_missing_indices": [1, 2],
            "possible_extra_annotation_indices": [],
            "uncertain_prediction_indices": [2],
            "duplicate_prediction_pairs": [],
            "duplicate_annotation_pairs": [],
            "empty_annotation_possible_people": False,
            "likely_correct": False,
            "audit_confidence": {"score": 0.7, "level": "MEDIUM"},
            "review_priority": "HIGH",
            "annotation_boxes_xyxy": [[15, 7.5, 25, 22.5]],
            "ai_predictions": [
                {"bbox_xyxy": [15, 7.5, 25, 22.5], "confidence": 0.9},
                {"bbox_xyxy": [24, 6, 36, 24], "confidence": 0.8},
                {"bbox_xyxy": [2, 2, 8, 10], "confidence": 0.15},
            ],
        }
        (self.package / "ai_audit_results.json").write_text(
            json.dumps({"results": {"review_0001": audit_record}}), encoding="utf-8"
        )

    def test_includes_ai_audit_without_changing_candidate_labels(self) -> None:
        audit_record = {
            "review_id": "review_0001",
            "camera_group": "Cam1",
            "manual_status": "PENDING",
            "annotation_count": 1,
            "ai_prediction_count": 2,
            "matched_count": 1,
            "possible_missing_indices": [1],
            "possible_extra_annotation_indices": [],
            "uncertain_prediction_indices": [],
            "duplicate_prediction_pairs": [],
            "duplicate_annotation_pairs": [],
            "empty_annotation_possible_people": False,
            "likely_correct": False,
            "audit_confidence": {"score": 0.7, "level": "MEDIUM"},
            "review_priority": "HIGH",
            "annotation_boxes_xyxy": [[15, 7.5, 25, 22.5]],
            "ai_predictions": [
                {"bbox_xyxy": [15, 7.5, 25, 22.5], "confidence": 0.9},
                {"bbox_xyxy": [25, 7.5, 35, 22.5], "confidence": 0.8},
            ],
        }
        (self.package / "ai_audit_results.json").write_text(
            json.dumps({"results": {"review_0001": audit_record}}), encoding="utf-8"
        )

        sample = self.store.get_sample("review_0001")
        samples, _, _ = self.store.list_samples()

        self.assertEqual(sample["audit"], audit_record)
        self.assertEqual(sample["labels"], self.candidate_text)
        self.assertEqual(samples[0]["audit"]["possible_missing_count"], 1)
        self.assertEqual(samples[0]["audit"]["review_priority"], "HIGH")
        self.assertEqual(
            (self.package / "labels" / "review_0001.txt").read_text(encoding="utf-8"),
            self.candidate_text,
        )

    def test_accepts_ai_box_into_separate_correction_without_deciding_sample(self) -> None:
        self.write_audit()

        labels, state, message = self.store.review_ai_predictions(
            "review_0001", "accept", 1, None, self.candidate_text
        )

        self.assertEqual(len(self.store.get_sample("review_0001")["labels"].splitlines()), 2)
        self.assertEqual(state["accepted_indices"], [1])
        self.assertIn("decision remains unchanged", message)
        self.assertFalse((self.package / "review_decisions.json").exists())
        self.assertEqual(
            (self.package / "labels" / "review_0001.txt").read_text(encoding="utf-8"),
            self.candidate_text,
        )
        self.assertEqual(validate_label_text(labels)[-1], [0.0, 0.75, 0.5, 0.3, 0.6])

    def test_bulk_accept_only_accepts_high_confidence_missing_boxes(self) -> None:
        self.write_audit()
        with self.assertRaises(ValueError):
            self.store.review_ai_predictions(
                "review_0001", "accept_many", None, [1, 2], self.candidate_text
            )

        labels, state, _ = self.store.review_ai_predictions(
            "review_0001", "accept_many", None, [1], self.candidate_text
        )
        self.assertEqual(state["accepted_indices"], [1])
        self.assertEqual(len(validate_label_text(labels)), 2)

    def test_rejecting_prediction_does_not_change_label_or_decision(self) -> None:
        self.write_audit()

        labels, state, _ = self.store.review_ai_predictions(
            "review_0001", "reject", 2, None, self.candidate_text
        )

        self.assertEqual(labels, self.candidate_text)
        self.assertEqual(state["rejected_indices"], [2])
        self.assertFalse((self.package / "review_decisions.json").exists())
        self.assertEqual((self.package / "labels" / "review_0001.txt").read_text(), self.candidate_text)

    def test_decision_status_enforces_approved_vs_corrected_boxes(self) -> None:
        with self.assertRaisesRegex(ValueError, "APPROVED requires"):
            self.store.save_decision(
                "review_0001",
                "APPROVED",
                "Reviewer",
                "",
                "0 0.750000 0.500000 0.300000 0.600000\n",
            )
        with self.assertRaisesRegex(ValueError, "CORRECTED requires"):
            self.store.save_decision(
                "review_0001", "CORRECTED", "Reviewer", "", self.candidate_text
            )
        self.assertFalse((self.package / "review_decisions.json").exists())

    def test_completion_report_counts_decisions_and_confirmed_boxes(self) -> None:
        self.store.save_decision("review_0001", "APPROVED", "Reviewer", "Verified", self.candidate_text)
        self.assertIn("- Approved: 1", self.store.completion_report())
        self.assertIn("- Pending: 0", self.store.completion_report())

    def test_bulk_accepts_and_approves_only_pending_samples(self) -> None:
        corrected_existing = "0 0.450000 0.500000 0.300000 0.500000\n"
        self.store.save_decision(
            "review_0001", "CORRECTED", "Reviewer", "Existing human decision", corrected_existing
        )

        (self.package / "images" / "review_0002.jpg").write_bytes(
            (self.package / "images" / "review_0001.jpg").read_bytes()
        )
        (self.package / "labels" / "review_0002.txt").write_text(self.candidate_text, encoding="utf-8")
        with (self.package / "review_manifest.csv").open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writerow(
                {
                    "review_id": "review_0002",
                    "source_image": "Cam1_frame_2.jpg",
                    "camera_group": "Cam1",
                    "person_boxes": "1",
                    "label_copy": "labels/review_0002.txt",
                    "overlay": "overlays/review_0002.jpg",
                    "review_status": "pending",
                    "reviewer": "",
                    "notes": "",
                }
            )
        audit_record = {
            "matches": [],
            "ai_predictions": [
                {"bbox_xyxy": [1, 1, 9, 12], "confidence": 0.8},
                {"bbox_xyxy": [30, 1, 35, 10], "confidence": 0.2},
            ],
        }
        (self.package / "ai_audit_results.json").write_text(
            json.dumps({"results": {"review_0002": audit_record}}), encoding="utf-8"
        )
        store = ReviewStore(self.package)

        result = store.bulk_accept_and_approve_pending()

        self.assertEqual(result, {"samples_approved": 1, "ai_boxes_added": 1, "already_decided_preserved": 1})
        decisions = json.loads((self.package / "review_decisions.json").read_text(encoding="utf-8"))
        self.assertEqual(decisions["review_0001"]["status"], "CORRECTED")
        self.assertEqual(decisions["review_0001"]["notes"], "Existing human decision")
        self.assertEqual(decisions["review_0002"]["status"], "APPROVED")
        self.assertTrue(decisions["review_0002"]["bulk_ai_approved"])
        self.assertFalse(decisions["review_0002"]["individual_visual_confirmation"])
        self.assertTrue(decisions["review_0002"]["corrected"])
        self.assertEqual(
            (self.package / "labels" / "review_0002.txt").read_text(encoding="utf-8"),
            self.candidate_text,
        )
        corrected = (self.package / "corrections" / "review_0002.txt").read_text()
        self.assertEqual(len(corrected.splitlines()), 2)
        decision, _, _ = store.save_decision(
            "review_0002", "APPROVED", "Human reviewer", "", corrected
        )
        self.assertFalse(decision["bulk_ai_approved"])
        self.assertTrue(decision["individual_visual_confirmation"])
        self.assertIn("Individually visually confirmed", decision["notes"])

    def test_saves_decision_and_correction_separately_from_candidate(self) -> None:
        corrected = "0 0.450000 0.500000 0.300000 0.500000\n0 0.800000 0.500000 0.100000 0.300000\n"
        decision, reviewed, changed = self.store.save_decision(
            "review_0001", "CORRECTED", "Reviewer", "Added missing person", corrected
        )

        self.assertEqual(decision["status"], "CORRECTED")
        self.assertTrue(decision["corrected"])
        self.assertEqual(reviewed, 1)
        self.assertTrue(changed)
        self.assertEqual((self.package / "labels" / "review_0001.txt").read_text(encoding="utf-8"), self.candidate_text)
        self.assertEqual(
            (self.package / "corrections" / "review_0001.txt").read_text(encoding="utf-8"),
            corrected,
        )
        self.assertEqual(self.store.get_sample("review_0001")["labels"], corrected)
        saved = json.loads((self.package / "review_decisions.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["review_0001"]["status"], "CORRECTED")

    def test_resetting_labels_to_candidate_keeps_correction_view_consistent(self) -> None:
        self.store.save_decision("review_0001", "CORRECTED", "R", "", "")
        self.assertEqual(self.store.get_sample("review_0001")["labels"], "")

        decision, _, changed = self.store.save_decision(
            "review_0001", "APPROVED", "R", "Rechecked", self.candidate_text
        )

        self.assertFalse(changed)
        self.assertFalse(decision["corrected"])
        self.assertEqual(self.store.get_sample("review_0001")["labels"], self.candidate_text)
        self.assertEqual((self.package / "labels" / "review_0001.txt").read_text(encoding="utf-8"), self.candidate_text)

    def test_rejects_invalid_labels_and_status(self) -> None:
        with self.assertRaises(ValueError):
            self.store.save_decision("review_0001", "APPROVED", "", "", "1 0.5 0.5 0.2 0.2")
        with self.assertRaises(ValueError):
            self.store.save_decision("review_0001", "PENDING", "", "", self.candidate_text)
        self.assertFalse((self.package / "review_decisions.json").exists())

    def test_requires_existing_manifest_package_and_sample_image(self) -> None:
        (self.package / "images" / "review_0001.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            ReviewStore(self.package)


class ReviewServerTests(ReviewFixtureMixin, unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()

        class Handler(ReviewHandler):
            store = self.store

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        super().tearDown()

    def test_http_reads_sample_and_saves_decision(self) -> None:
        with urlopen(f"{self.base_url}/api/sample/review_0001") as response:
            sample = json.loads(response.read())
        self.assertEqual(sample["camera_group"], "Cam1")
        self.assertEqual(sample["labels"], self.candidate_text)

        body = json.dumps(
            {
                "status": "APPROVED",
                "reviewer": "QA",
                "notes": "Boxes match",
                "labels": self.candidate_text,
            }
        ).encode()
        request = Request(
            f"{self.base_url}/api/sample/review_0001",
            data=body,
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request) as response:
            result = json.loads(response.read())
        self.assertEqual(result["decision"]["status"], "APPROVED")
        self.assertEqual(result["reviewed"], 1)
        self.assertFalse(result["corrected"])
        self.assertFalse((self.package / "corrections").exists())

    def test_http_accepts_ai_suggestion_without_creating_a_decision(self) -> None:
        audit_record = {
            "review_id": "review_0001",
            "camera_group": "Cam1",
            "matches": [],
            "possible_missing_indices": [0],
            "ai_predictions": [{"bbox_xyxy": [12, 3, 28, 27], "confidence": 0.9}],
        }
        (self.package / "ai_audit_results.json").write_text(
            json.dumps({"results": {"review_0001": audit_record}}), encoding="utf-8"
        )
        body = json.dumps(
            {
                "action": "accept",
                "prediction_index": 0,
                "labels": self.candidate_text,
            }
        ).encode()
        request = Request(
            f"{self.base_url}/api/sample/review_0001/ai-review",
            data=body,
            method="PUT",
            headers={"Content-Type": "application/json"},
        )

        with urlopen(request) as response:
            result = json.loads(response.read())

        self.assertEqual(result["ai_review_state"]["accepted_indices"], [0])
        self.assertEqual(len(result["labels"].splitlines()), 2)
        self.assertFalse((self.package / "review_decisions.json").exists())
        self.assertTrue((self.package / "corrections" / "review_0001.txt").is_file())

    def test_http_report_endpoint_returns_progress_report(self) -> None:
        with urlopen(f"{self.base_url}/api/report/download") as response:
            report = response.read().decode("utf-8")
        self.assertIn("Annotation review progress report", report)
        self.assertIn("Pending: 1", report)

    def test_http_rejects_invalid_label_text(self) -> None:
        body = json.dumps(
            {
                "status": "APPROVED",
                "reviewer": "",
                "notes": "",
                "labels": "0 2 0.5 0.2 0.2",
            }
        ).encode()
        request = Request(
            f"{self.base_url}/api/sample/review_0001",
            data=body,
            method="PUT",
            headers={"Content-Type": "application/json"},
        )
        with self.assertRaises(HTTPError) as raised:
            urlopen(request)
        self.assertEqual(raised.exception.code, 400)
        self.assertFalse((self.package / "review_decisions.json").exists())


if __name__ == "__main__":
    unittest.main()

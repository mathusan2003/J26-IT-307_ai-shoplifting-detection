from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.audit_annotation_quality import (
    HIGH_PRIORITY,
    MEDIUM_PRIORITY,
    _match_boxes,
    _verify_decision_backup,
    box_iou,
    make_audit_record,
)


class AuditAnnotationQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = {"review_id": "review_0001", "camera_group": "Cam1"}
        self.matching_prediction = {"bbox": [40, 18, 60, 42], "confidence": 0.9}

    def test_box_iou_and_one_to_one_matching(self) -> None:
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        matches = _match_boxes(
            [[40, 18, 60, 42], [40, 18, 60, 42]],
            [self.matching_prediction],
        )
        self.assertEqual(len(matches), 1)

    def test_flags_unmatched_predictions_and_uncertain_detections(self) -> None:
        record = make_audit_record(
            self.sample,
            "0 0.500000 0.500000 0.200000 0.400000\n",
            [
                self.matching_prediction,
                {"bbox": [70, 18, 90, 42], "confidence": 0.8},
                {"bbox": [0, 0, 10, 10], "confidence": 0.1},
            ],
            100,
            60,
            "PENDING",
        )

        self.assertEqual(record["matched_count"], 1)
        self.assertEqual(record["possible_missing_indices"], [1])
        self.assertEqual(record["uncertain_prediction_indices"], [2])
        self.assertEqual(record["review_priority"], HIGH_PRIORITY)

    def test_flags_empty_labels_with_possible_people(self) -> None:
        record = make_audit_record(
            self.sample, "", [self.matching_prediction], 100, 60, "PENDING"
        )

        self.assertTrue(record["empty_annotation_possible_people"])
        self.assertEqual(record["possible_missing_indices"], [0])
        self.assertEqual(record["annotation_count"], 0)

    def test_flags_unmatched_annotations_as_possible_extras(self) -> None:
        record = make_audit_record(
            self.sample,
            "0 0.100000 0.100000 0.100000 0.200000\n",
            [self.matching_prediction],
            100,
            60,
            "PENDING",
        )

        self.assertEqual(record["possible_extra_annotation_indices"], [0])
        self.assertEqual(record["possible_missing_indices"], [0])
        self.assertEqual(record["review_priority"], HIGH_PRIORITY)

    def test_duplicate_predictions_and_low_confidence_only(self) -> None:
        duplicate = make_audit_record(
            self.sample,
            "",
            [self.matching_prediction, self.matching_prediction],
            100,
            60,
            "PENDING",
        )
        self.assertEqual(len(duplicate["duplicate_prediction_pairs"]), 1)

        uncertain = make_audit_record(
            self.sample,
            "",
            [{"bbox": [0, 0, 10, 10], "confidence": 0.1}],
            100,
            60,
            "PENDING",
        )
        self.assertEqual(uncertain["uncertain_prediction_indices"], [0])
        self.assertEqual(uncertain["review_priority"], MEDIUM_PRIORITY)

    def test_flags_duplicate_annotation_boxes(self) -> None:
        duplicate_label = "0 0.500000 0.500000 0.200000 0.400000\n"
        record = make_audit_record(
            self.sample,
            duplicate_label + duplicate_label,
            [self.matching_prediction],
            100,
            60,
            "PENDING",
        )

        self.assertEqual(len(record["duplicate_annotation_pairs"]), 1)
        self.assertEqual(record["review_priority"], HIGH_PRIORITY)
        self.assertFalse(record["likely_correct"])

    def test_decision_backup_must_match_before_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            decision_path = package / "review_decisions.json"
            backup_path = package / "review_decisions.backup-20260101-000000.json"
            decision_bytes = b'{"review_0001":{"status":"CORRECTED"}}\n'
            decision_path.write_bytes(decision_bytes)
            backup_path.write_bytes(decision_bytes)

            self.assertEqual(
                _verify_decision_backup(package, decision_path, decision_bytes),
                backup_path.name,
            )
            backup_path.write_bytes(b"{}")
            with self.assertRaises(RuntimeError):
                _verify_decision_backup(package, decision_path, decision_bytes)


if __name__ == "__main__":
    unittest.main()

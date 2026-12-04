import unittest

from scripts.audit_full_person_dataset import (
    _assign_splits,
    _make_record,
    box_iou,
    validate_yolo_labels,
)
from scripts.train_pseudo_dataset import select_verified_device


class FullDatasetAuditTests(unittest.TestCase):
    def test_validate_person_yolo_labels(self):
        self.assertEqual(
            validate_yolo_labels("0 0.5 0.5 0.2 0.4"),
            [[0.0, 0.5, 0.5, 0.2, 0.4]],
        )
        with self.assertRaises(ValueError):
            validate_yolo_labels("1 0.5 0.5 0.2 0.4")
        with self.assertRaises(ValueError):
            validate_yolo_labels("0 1.0 0.5 0.2 0.4")

    def test_iou_of_identical_boxes(self):
        self.assertEqual(box_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_strong_two_model_support_auto_accepts_labels(self):
        record = self._record()
        self.assertEqual(_make_record(record)["status"], "AUTO_ACCEPTED")

    def test_missing_box_requires_strong_two_model_consensus(self):
        record = self._record()
        record["predictions_primary"].append(
            {"bbox": [5, 5, 20, 20], "confidence": 0.90}
        )
        record["predictions_secondary"].append(
            {"bbox": [6, 5, 21, 20], "confidence": 0.92}
        )
        audited = _make_record(record)
        self.assertEqual(audited["status"], "AUTO_CORRECTED")
        self.assertEqual(len(audited["possible_missing_boxes"]), 1)
        self.assertEqual(len(audited["suggested_label_lines"]), 2)

    def test_camera_and_near_duplicate_groups_do_not_leak(self):
        records = [
            {"candidate_id": "a", "camera_group": "Cam1"},
            {"candidate_id": "b", "camera_group": "Cam1"},
            {"candidate_id": "c", "camera_group": "Cam2"},
            {"candidate_id": "d", "camera_group": "Cam3"},
        ]
        _assign_splits(records, 42, [("a", "c", 1)])
        self.assertEqual(records[0]["split"], records[1]["split"])
        self.assertEqual(records[0]["split"], records[2]["split"])
        self.assertNotEqual(records[0]["split"], records[3]["split"])

    def test_training_requires_verified_cuda_and_memory(self):
        self.assertEqual(select_verified_device(True, 5 * 1024**3), 0)
        with self.assertRaises(RuntimeError):
            select_verified_device(False, 5 * 1024**3)
        with self.assertRaises(RuntimeError):
            select_verified_device(True, 2 * 1024**3)

    @staticmethod
    def _record():
        return {
            "width": 100,
            "height": 100,
            "label_boxes": [[0, 0.5, 0.5, 0.4, 0.4]],
            "predictions_primary": [
                {"bbox": [30, 30, 70, 70], "confidence": 0.85}
            ],
            "predictions_secondary": [
                {"bbox": [31, 31, 71, 71], "confidence": 0.83}
            ],
            "tv_boxes": [],
            "source_class": "core_labeled",
            "label_valid": True,
            "label_error": None,
            "invalid_image": None,
            "duplicate_of": None,
        }


if __name__ == "__main__":
    unittest.main()

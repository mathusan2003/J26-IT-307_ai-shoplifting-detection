import json
import tempfile
import unittest
from pathlib import Path

from evaluate import evaluate_files
from src.ground_truth import (
    create_sequence_template,
    create_split_manifest,
    review_package_summary,
    sequence_to_evaluation_frames,
    validate_tracking_sequence,
)


REVIEWED_AT = "2026-12-04T12:00:00+00:00"


def reviewed_record(status="VERIFIED"):
    return {
        "review_status": status,
        "reviewer": "reviewer-1",
        "reviewed_at": REVIEWED_AT,
    }


def sequence_document():
    return {
        "schema_version": 1,
        "camera_id": "camera-1",
        "sequence_id": "video-1",
        "split": "test",
        "frames": [
            {
                "frame_id": 0,
                "image": "frames/000000.jpg",
                **reviewed_record(),
                "tracks": [
                    {
                        "person_id": 1,
                        "bbox": [10, 20, 40, 100],
                        **reviewed_record(),
                    }
                ],
            }
        ],
    }


class TrackingGroundTruthTests(unittest.TestCase):
    def test_templates_start_unreviewed_without_promoting_candidate_labels(self):
        # The contract requires a real timestamp and image size for every frame (see src/ground_truth.py),
        # so the template manifest must supply them. Values here are fixture data only.
        template = create_sequence_template(
            "camera-1",
            "video-1",
            [{
                "frame_id": 0,
                "image": "frames/000000.jpg",
                "timestamp": "00:00:00.000",
                "image_width": 1280,
                "image_height": 720,
            }],
        )
        self.assertEqual(template["frames"][0]["review_status"], "UNREVIEWED")
        self.assertEqual(template["frames"][0]["tracks"], [])
        self.assertIsNone(template["split"])

    def test_verified_sequence_exports_persistent_person_ids_and_boxes(self):
        document = sequence_document()
        self.assertEqual(validate_tracking_sequence(document, require_evaluable=True), [])
        frames = sequence_to_evaluation_frames(document)
        self.assertEqual(frames[0]["tracks"][0]["person_id"], 1)
        self.assertEqual(frames[0]["tracks"][0]["bbox"], [10.0, 20.0, 40.0, 100.0])

    def test_unreviewed_annotations_cannot_be_used_as_ground_truth(self):
        document = sequence_document()
        document["frames"][0]["tracks"][0]["review_status"] = "UNREVIEWED"
        document["frames"][0]["tracks"][0]["reviewer"] = ""
        document["frames"][0]["tracks"][0]["reviewed_at"] = None
        errors = validate_tracking_sequence(document, require_evaluable=True)
        self.assertTrue(any("UNREVIEWED" in error for error in errors))

    def test_duplicate_annotations_are_rejected(self):
        document = sequence_document()
        duplicate = {
            "person_id": 2,
            "bbox": [10, 20, 40, 100],
            **reviewed_record(),
        }
        document["frames"][0]["tracks"].append(duplicate)
        errors = validate_tracking_sequence(document, require_evaluable=True)
        self.assertTrue(any("duplicate bounding boxes" in error for error in errors))

    def test_sequence_splits_are_deterministic_and_keep_each_group_together(self):
        sequences = [
            {
                "camera_id": "camera-1",
                "sequence_id": f"video-{index}",
                "frames": [{"frame_id": frame} for frame in range(10)],
            }
            for index in range(6)
        ]
        first = create_split_manifest(sequences, seed=7)
        second = create_split_manifest(sequences, seed=7)
        self.assertEqual(first, second)
        assignments = first["assignments"]
        keys = {(row["camera_id"], row["sequence_id"]) for row in assignments}
        self.assertEqual(len(keys), len(sequences))
        self.assertEqual(
            {row["split"] for row in assignments},
            {"train", "val", "test"},
        )
        self.assertTrue(all(row["frame_count"] == 10 for row in assignments))

    def test_bulk_approved_image_decisions_are_not_counted_as_tracking_ground_truth(self):
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            (package / "review_manifest.csv").write_text(
                "review_id,source_image\nreview_0001,a.jpg\nreview_0002,b.jpg\n",
                encoding="utf-8",
            )
            (package / "review_decisions.json").write_text(
                json.dumps(
                    {
                        "review_0001": {
                            "status": "APPROVED",
                            "reviewer": "batch",
                            "updated_at": REVIEWED_AT,
                            "bulk_ai_approved": True,
                        },
                        "review_0002": {
                            "status": "CORRECTED",
                            "reviewer": "reviewer-1",
                            "updated_at": REVIEWED_AT,
                        },
                    }
                ),
                encoding="utf-8",
            )
            summary = review_package_summary(package)
        self.assertEqual(summary["bulk_approved_unverified"], 1)
        self.assertEqual(summary["reviewer_and_timestamp_attributed_image_decisions"], 1)
        self.assertEqual(summary["tracking_ground_truth_sequences"], 0)

    def test_missing_ground_truth_is_reported_as_unavailable_not_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            predictions = root / "predictions.json"
            predictions.write_text(
                json.dumps(
                    [{"frame_id": 0, "tracks": [{"person_id": 1, "bbox": [10, 20, 40, 100]}]}]
                ),
                encoding="utf-8",
            )
            result = evaluate_files(
                predictions,
                root / "missing-ground-truth.json",
                camera_id="camera-1",
                sequence_id="video-1",
            )
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["ground_truth_available"])
        self.assertIsNone(result["metrics"])
        self.assertIn("missing-ground-truth.json", result["reason"])

    def test_only_matching_verified_test_sequence_enables_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prediction_path = root / "predictions.json"
            ground_truth_path = root / "ground-truth.json"
            prediction_path.write_text(
                json.dumps(
                    {
                        "camera_id": "camera-1",
                        "sequence_id": "video-1",
                        "frames": [
                            {
                                "frame_id": 0,
                                "tracks": [{"person_id": 9, "bbox": [10, 20, 40, 100]}],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ground_truth_path.write_text(json.dumps(sequence_document()), encoding="utf-8")
            result = evaluate_files(prediction_path, ground_truth_path)
        self.assertEqual(result["status"], "available")
        self.assertTrue(result["ground_truth_available"])
        self.assertEqual(result["metrics"]["mota"], 1.0)
        self.assertEqual(result["metrics"]["motp"], 1.0)
        self.assertIsNone(result["metrics"]["hota"])

    def test_non_test_sequence_does_not_produce_evaluation_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prediction_path = root / "predictions.json"
            ground_truth_path = root / "ground-truth.json"
            prediction_path.write_text(
                json.dumps(
                    {
                        "camera_id": "camera-1",
                        "sequence_id": "video-1",
                        "frames": [{"frame_id": 0, "tracks": []}],
                    }
                ),
                encoding="utf-8",
            )
            document = sequence_document()
            document["split"] = "train"
            ground_truth_path.write_text(json.dumps(document), encoding="utf-8")
            result = evaluate_files(prediction_path, ground_truth_path)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["metrics"])


if __name__ == "__main__":
    unittest.main()

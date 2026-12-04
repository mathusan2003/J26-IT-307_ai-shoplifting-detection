import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_full_person_audit import summarize


class SummarizeFullPersonAuditTests(unittest.TestCase):
    def test_summarize_saved_predictions(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = {
                "candidate_id": "sample",
                "invalid_image": None,
                "duplicate_of": None,
                "annotation_count": 1,
                "possible_missing_boxes": [],
                "possible_extra_annotation_indices": [],
                "duplicate_annotation_pairs": [],
                "empty_label_possible_people": False,
                "model_disagreement": [],
                "matched_count_yolov8n": 1,
                "matched_count_project_finetune": 1,
                "status": "AUTO_ACCEPTED",
                "camera_group": "Cam1",
                "source": "cam multi-person",
            }
            (output / "full_audit_results.jsonl").write_text(
                json.dumps(result) + "\n", encoding="utf-8"
            )
            raw = [
                {"candidate_id": "sample", "model": model, "predictions": [
                    {"bbox": [1, 2, 3, 4], "confidence": 0.9}
                ]}
                for model in ("predictions_primary", "predictions_secondary")
            ]
            (output / "raw_predictions.jsonl").write_text(
                "\n".join(json.dumps(row) for row in raw) + "\n",
                encoding="utf-8",
            )
            report = summarize(output)
            self.assertEqual(report["successfully_processed"], 1)
            self.assertEqual(
                report["ai_predicted_person_boxes"],
                {"predictions_primary": 1, "predictions_secondary": 1},
            )
            self.assertTrue((output / "detailed_audit_report.md").is_file())


if __name__ == "__main__":
    unittest.main()

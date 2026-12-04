import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.validate_pseudo_dataset import validate_dataset


class ValidatePseudoDatasetTests(unittest.TestCase):
    def test_valid_dataset_creates_report_and_visual_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "dataset"
            records = []
            for value, (split, camera) in enumerate(
                (("train", "Cam1"), ("val", "Cam2"), ("test", "Cam3")),
                start=1,
            ):
                candidate_id = f"{camera}__sample"
                image_dir = dataset / "images" / split
                label_dir = dataset / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                image_path = image_dir / f"{candidate_id}.jpg"
                self.assertTrue(
                    cv2.imwrite(
                        str(image_path),
                        np.full((64, 64, 3), value * 40, dtype=np.uint8),
                    )
                )
                (label_dir / f"{candidate_id}.txt").write_text(
                    "0 0.5 0.5 0.25 0.5\n", encoding="utf-8"
                )
                records.append(
                    {
                        "candidate_id": candidate_id,
                        "split": split,
                        "source_sequence": camera,
                        "camera_group": camera,
                        "near_duplicate_pairs": [],
                    }
                )
            audit_path = root / "audit.jsonl"
            audit_path.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            report = validate_dataset(dataset, audit_path, sample_count=1)
            self.assertTrue(report["quality_pass"])
            self.assertEqual(report["images_per_split"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(len(report["visual_samples"]), 3)
            self.assertTrue((dataset / "quality_report.json").is_file())


if __name__ == "__main__":
    unittest.main()

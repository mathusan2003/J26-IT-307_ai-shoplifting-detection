from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.export_annotation_review import export_review_sample


class AnnotationReviewExportTests(unittest.TestCase):
    def test_export_is_deterministic_camera_stratified_and_preserves_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for camera in ("Cam1", "Cam2"):
                for index in range(3):
                    image = source / f"{camera}_{index}.jpg"
                    Image.new("RGB", (32, 24), color="white").save(image)
                    label = image.with_suffix(".txt")
                    label.write_text(
                        "" if index == 0 else "0 0.5 0.5 0.25 0.5\n",
                        encoding="utf-8",
                    )

            first = root / "review_a"
            second = root / "review_b"
            result = export_review_sample(source, first, sample_size=4, seed=7)
            export_review_sample(source, second, sample_size=4, seed=7)

            self.assertEqual(result["source_images"], 6)
            self.assertEqual(result["review_images"], 4)
            self.assertEqual(result["camera_groups"], 2)
            self.assertEqual(
                (first / "review_manifest.csv").read_bytes(),
                (second / "review_manifest.csv").read_bytes(),
            )
            with (first / "review_manifest.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["review_status"] == "pending" for row in rows))
            self.assertEqual(len(list((first / "overlays").glob("*.jpg"))), 4)
            self.assertEqual(len(list((source).glob("*.txt"))), 6)

    def test_existing_review_output_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            image = source / "Cam1_1.jpg"
            Image.new("RGB", (8, 8)).save(image)
            image.with_suffix(".txt").write_text("", encoding="utf-8")
            output = root / "review"
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("unchanged", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                export_review_sample(source, output, sample_size=1)

            self.assertEqual(marker.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()

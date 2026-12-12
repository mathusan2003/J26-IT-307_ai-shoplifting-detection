import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from src.project_testset import (box_problems, compare_to_predictions, dhash, duplicate_pairs, hamming, iou,  # noqa: E402
                                 parse_label_file, parse_name, select_spread, split_sequences, to_xyxy)


class LabelTests(unittest.TestCase):
    def write(self, text):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        p = Path(d.name) / "a.txt"
        p.write_text(text)
        return p

    def test_missing_empty_and_bad_lines(self):
        self.assertEqual(parse_label_file(Path("nope.txt"))[1], ["missing label file"])
        self.assertEqual(parse_label_file(self.write(""))[0], [])
        rows, problems = parse_label_file(self.write("0 0.5 0.5 0.2 0.4\n0 0.5 0.5\n0 a b c d\n0 nan 0.5 0.1 0.1\n"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(problems), 3)

    def test_box_problems(self):
        self.assertEqual(box_problems((0, 0.5, 0.5, 0.2, 0.3)), [])
        self.assertIn("class 1 is not 0 (person)", box_problems((1, 0.5, 0.5, 0.2, 0.3)))
        self.assertTrue(any("outside" in p for p in box_problems((0, 0.95, 0.5, 0.2, 0.3))))
        self.assertTrue(any("zero" in p for p in box_problems((0, 0.5, 0.5, 0.0, 0.3))))
        self.assertTrue(any("larger" in p for p in box_problems((0, 0.5, 0.5, 1.2, 0.3))))
        self.assertTrue(any("centre" in p for p in box_problems((0, -0.1, 0.5, 0.2, 0.3))))

    def test_iou_and_duplicates(self):
        a = (0, 0, 10, 10)
        self.assertAlmostEqual(iou(a, a), 1.0)
        self.assertEqual(iou(a, (20, 20, 30, 30)), 0.0)
        self.assertEqual(duplicate_pairs([a, (0, 0, 10, 10.5), (50, 50, 60, 60)]), [(0, 1)])
        self.assertEqual(to_xyxy((0, 0.5, 0.5, 0.5, 0.5), 100, 200), (25.0, 50.0, 75.0, 150.0))


class SequenceTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(parse_name("Cam13_1761164580"), ("Cam13", 1761164580))
        self.assertIsNone(parse_name("review_0001"))

    def test_sequences_split_on_gaps(self):
        self.assertEqual(split_sequences([100, 101, 102, 500, 501, 99], max_gap=30), [0, 0, 0, 1, 1, 0])


class SelectionTests(unittest.TestCase):
    def test_no_adjacent_or_duplicate_frames(self):
        cands = [{"ts": t, "hash": (t * 0x9E3779B97F4A7C15) & (2 ** 64 - 1), "people": t % 4} for t in range(0, 600)]
        picked = select_spread(cands, per_group=20, min_gap_s=15, min_hamming=6)
        self.assertEqual(len(picked), 20)
        for i, a in enumerate(picked):
            for b in picked[i + 1:]:
                self.assertGreaterEqual(abs(a["ts"] - b["ts"]), 15)
                self.assertGreaterEqual(hamming(a["hash"], b["hash"]), 6)

    def test_identical_images_are_picked_once(self):
        cands = [{"ts": t * 100, "hash": 0b1010, "people": 1} for t in range(10)]
        self.assertEqual(len(select_spread(cands, per_group=5, min_gap_s=1, min_hamming=4)), 1)

    def test_empty(self):
        self.assertEqual(select_spread([], 5, 1, 1), [])

    def test_dhash_distinguishes_images(self):
        rng = np.random.default_rng(0)
        a = rng.integers(0, 255, (60, 80), dtype=np.uint8)
        b = rng.integers(0, 255, (60, 80), dtype=np.uint8)
        self.assertEqual(dhash(a), dhash(a.copy()))
        self.assertGreater(hamming(dhash(a), dhash(b)), 8)
        self.assertLessEqual(hamming(dhash(a), dhash(cv2.GaussianBlur(a, (3, 3), 0))), 40)


class ComparisonTests(unittest.TestCase):
    def test_missing_and_extra_flags(self):
        labels = [(0, 0, 100, 100), (500, 500, 600, 600)]
        preds = [(2, 2, 100, 100, 0.9), (200, 200, 300, 300, 0.9), (700, 700, 800, 800, 0.2)]
        r = compare_to_predictions(labels, preds)
        self.assertEqual(r["matched"], 1)
        self.assertEqual(len(r["possible_missing"]), 1)  # the confident unmatched prediction only
        self.assertEqual(r["possible_extra"], [(500, 500, 600, 600)])


class QualityCheckTests(unittest.TestCase):
    def build(self, tmp: Path):
        (tmp / "images" / "test").mkdir(parents=True)
        (tmp / "labels" / "test").mkdir(parents=True)
        rng = np.random.default_rng(1)
        rows = []
        for i, (name, label) in enumerate([
            ("Cam20_1000.jpg", "0 0.5 0.5 0.2 0.4\n"),
            ("Cam20_2000.jpg", "0 0.5 0.5 0.2 0.4\n0 0.5 0.5 0.2 0.4\n"),  # duplicate boxes
            ("Cam20_3000.jpg", "0 0.95 0.5 0.3 0.4\n1 0.3 0.3 0.1 0.1\n"),  # out of frame + wrong class
            ("Cam20_4000.jpg", ""),                                          # empty
        ]):
            img = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp / "images" / "test" / name), img)
            (tmp / "labels" / "test" / name.replace(".jpg", ".txt")).write_text(label)
            rows.append({"image": f"images/test/{name}", "original_filename": name, "camera_group": "Cam20", "sequence": "Cam20_seq000",
                         "timestamp": 1000 * (i + 1), "width": 80, "height": 60})
        # a missing label file and an image listed but absent
        cv2.imwrite(str(tmp / "images" / "test" / "Cam20_5000.jpg"), rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
        rows.append({"image": "images/test/Cam20_5000.jpg", "original_filename": "Cam20_5000.jpg", "camera_group": "Cam20",
                     "sequence": "Cam20_seq000", "timestamp": 5000, "width": 80, "height": 60})
        rows.append({"image": "images/test/Cam20_6000.jpg", "original_filename": "Cam20_6000.jpg", "camera_group": "Cam21",
                     "sequence": "Cam20_seq000", "timestamp": 6000, "width": 80, "height": 60})
        with (tmp / "manifest.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (tmp / "test.txt").write_text("\n".join((tmp / r["image"]).as_posix() for r in rows[:5]) + "\n")

    def test_detects_each_problem(self):
        import project_testset_quality as q

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            result = q.run_checks(tmp, {})
        c = result["issue_counts"]
        self.assertEqual(c["duplicate_boxes"], 1)
        self.assertGreaterEqual(c["negative_or_out_of_frame"], 1)
        self.assertEqual(c["conflicting_class"], 1)
        self.assertEqual(c["empty_annotation_file"], 1)
        self.assertEqual(c["missing_annotation_file"], 1)
        self.assertEqual(c["invalid_image_reference"], 1)
        self.assertGreaterEqual(c["camera_grouping"], 1)

    def test_clean_set_has_no_issues_and_flags_leaks(self):
        import project_testset_quality as q

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            img = cv2.imread(str(tmp / "images" / "test" / "Cam20_1000.jpg"), cv2.IMREAD_GRAYSCALE)
            result = q.run_checks(tmp, {"train_img.jpg": dhash(img)})
        self.assertEqual(result["issue_counts"]["near_duplicate_of_training_or_validation_image"], 1)


if __name__ == "__main__":
    unittest.main()

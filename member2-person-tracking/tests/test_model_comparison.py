import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.model_comparison import OFFLINE_LABEL_BASIS, TRACKING_LABEL_BASIS, load_comparisons  # noqa: E402


class LoadComparisonsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cmp_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_missing_root_returns_no_entries_and_notices(self):
        data = load_comparisons(self.tmp / "absent")
        self.assertEqual(data["entries"], [])
        self.assertEqual(data["offline_label_basis"], OFFLINE_LABEL_BASIS)
        self.assertEqual(data["tracking_label_basis"], TRACKING_LABEL_BASIS)
        self.assertIn("run_model_comparison.py", data["run_command"])

    def test_reads_entries_and_reports_unreadable_ones(self):
        good = self.tmp / "yolov8n"
        good.mkdir()
        (good / "comparison_entry.json").write_text(json.dumps({"status": "completed", "offline": {"mAP50": 0.84}}), encoding="utf-8")
        bad = self.tmp / "broken"
        bad.mkdir()
        (bad / "comparison_entry.json").write_text("{not json", encoding="utf-8")
        data = load_comparisons(self.tmp)
        by_folder = {e["folder"]: e for e in data["entries"]}
        self.assertEqual(by_folder["yolov8n"]["offline"]["mAP50"], 0.84)
        self.assertEqual(by_folder["broken"]["status"], "unreadable")

    def test_loader_is_read_only(self):
        entry = self.tmp / "m"
        entry.mkdir()
        path = entry / "comparison_entry.json"
        path.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
        before = path.read_bytes()
        load_comparisons(self.tmp)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in entry.iterdir()), ["comparison_entry.json"])


class RunnerHelperTests(unittest.TestCase):
    def test_safe_name_keeps_stem_only(self):
        import run_model_comparison as rmc

        self.assertEqual(rmc.safe_name("models/yolov8n.pt"), "yolov8n")
        self.assertEqual(rmc.safe_name("outputs/x y/best (2).pt"), "best_2")

    def test_runner_path_checks_come_from_registry(self):
        # The runner calls validate_selection first, so traversal is refused before any load.
        from src.model_registry import ModelRejected, validate_selection

        with self.assertRaises(ModelRejected):
            validate_selection("../secret.pt", ROOT)


if __name__ == "__main__":
    unittest.main()

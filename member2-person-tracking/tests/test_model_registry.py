"""Tests for the dashboard model selector: person-class rule, approved locations and checkpoint validation.

Checkpoint reads are CPU-only and read-only. No model is loaded to the GPU.
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import resolve_person_class_id  # noqa: E402
from src.model_registry import (  # noqa: E402
    ModelRejected,
    describe_checkpoint,
    discover_checkpoints,
    validate_selection,
)


class PersonClassRuleTests(unittest.TestCase):
    def test_single_item_class_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_person_class_id({0: "item"})

    def test_person_is_found_by_name_not_by_index(self):
        self.assertEqual(resolve_person_class_id({0: "item", 1: "person"}), 1)

    def test_list_names_are_supported(self):
        self.assertEqual(resolve_person_class_id(["person", "car"]), 0)

    def test_two_person_classes_are_rejected(self):
        with self.assertRaises(ValueError):
            resolve_person_class_id({0: "person", 1: "Person"})

    def test_missing_names_are_rejected(self):
        with self.assertRaises(ValueError):
            resolve_person_class_id(None)


class DiscoveryTests(unittest.TestCase):
    def test_only_approved_locations_are_listed_and_backup_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models" / "backup").mkdir(parents=True)
            (root / "models" / "a.pt").write_bytes(b"x")
            (root / "models" / "backup" / "b.pt").write_bytes(b"x")
            (root / "elsewhere").mkdir()
            (root / "elsewhere" / "c.pt").write_bytes(b"x")
            run = root / "outputs" / "cam_group_experiment_20261207" / "runs" / "r1" / "weights"
            run.mkdir(parents=True)
            (run / "best.pt").write_bytes(b"x")
            found = discover_checkpoints(root)
            self.assertEqual(
                found,
                [
                    "models/a.pt",
                    "outputs/cam_group_experiment_20261207/runs/r1/weights/best.pt",
                ],
            )


class CheckpointValidationTests(unittest.TestCase):
    def test_coco_model_is_compatible_with_person_at_index_zero(self):
        info = describe_checkpoint("models/yolov8n.pt")
        self.assertTrue(info["compatible"], info["reason"])
        self.assertEqual(info["person_class_id"], 0)
        self.assertEqual(info["class_count"], 80)

    def test_finetuned_person_model_is_compatible(self):
        info = describe_checkpoint("models/yolov8n_finetuned.pt")
        self.assertTrue(info["compatible"], info["reason"])
        self.assertEqual(info["class_names"], {"0": "person"})

    def test_item_checkpoint_is_rejected_with_reason(self):
        info = describe_checkpoint("models/yolov8n-person-track.pt")
        self.assertFalse(info["compatible"])
        self.assertIn("item", info["reason"])

    def test_validate_selection_accepts_compatible_model(self):
        info = validate_selection("models/yolov8n.pt")
        self.assertTrue(info["compatible"])
        self.assertTrue(Path(info["abs_path"]).is_file())

    def test_validate_selection_rejects_incompatible_model(self):
        with self.assertRaises(ModelRejected) as ctx:
            validate_selection("models/yolov8n-person-track.pt")
        self.assertIn("item", str(ctx.exception))

    def test_validate_selection_rejects_paths_outside_the_list(self):
        for bad in ("../secret.pt", "models/backup/yolov8n-person-track.pt", "", "C:/Windows/x.pt"):
            with self.subTest(path=bad), self.assertRaises(ModelRejected):
                validate_selection(bad)


if __name__ == "__main__":
    unittest.main()

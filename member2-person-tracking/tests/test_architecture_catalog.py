"""Architecture selector tests: identification from a checkpoint's recorded structure, never the filename."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import architecture_catalog as cat  # noqa: E402
from src.model_registry import ModelRejected, validate_selection  # noqa: E402


class _Block:
    pass


class C2f(_Block):
    pass


class C3k2(_Block):
    pass


class _Network:
    def __init__(self, depth, width, blocks):
        self.yaml = {"depth_multiple": depth, "width_multiple": width}
        self._blocks = [block() for block in blocks]

    def modules(self):
        return self._blocks


class IdentifyTests(unittest.TestCase):
    def test_yolov8_scales_are_identified_from_multiples(self):
        for scale, (d, w) in cat.SCALE_MULTIPLES["YOLOv8"].items():
            self.assertEqual(cat.identify_architecture(_Network(d, w, [C2f])), ("YOLOv8", scale))

    def test_yolo11_block_type_identifies_family(self):
        self.assertEqual(cat.identify_architecture(_Network(0.5, 0.5, [C3k2])), ("YOLO11", "s"))

    def test_yolo26_is_identified_from_end2end_head_and_scale(self):
        network = _Network(None, None, [C3k2])
        network.yaml = {"scale": "n", "end2end": True}
        self.assertEqual(cat.identify_architecture(network), ("YOLO26", "n"))

    def test_unknown_structure_is_not_guessed(self):
        self.assertEqual(cat.identify_architecture(_Network(0.33, 0.25, [])), (None, None))
        self.assertEqual(cat.identify_architecture(_Network(0.12, 0.34, [C2f])), ("YOLOv8", None))
        self.assertEqual(cat.identify_architecture(object()), (None, None))


class ParseAndAvailabilityTests(unittest.TestCase):
    def test_parse_choice(self):
        self.assertEqual(cat.parse_choice("YOLOv8n"), ("YOLOv8", "n"))
        self.assertEqual(cat.parse_choice("YOLO11x"), ("YOLO11", "x"))
        self.assertIsNone(cat.parse_choice(""))
        self.assertIsNone(cat.parse_choice(None))
        with self.assertRaises(ValueError):
            cat.parse_choice("YOLOv9z")

    def test_missing_weights_show_download_required_and_never_download(self):
        small = next(c for c in cat.CHOICES if c["id"] == "YOLOv8s")
        status = cat.choice_status(small, ROOT)
        self.assertEqual(status["availability"], "Download required")
        self.assertIsNone(status["local_weights"])
        self.assertIn("approval", status["download_approval"].lower())

    def test_yolov8n_is_available_locally(self):
        nano = next(c for c in cat.CHOICES if c["id"] == "YOLOv8n")
        self.assertEqual(cat.choice_status(nano, ROOT)["availability"], "Available locally")


class ValidationTests(unittest.TestCase):
    def test_matching_architecture_is_accepted(self):
        info = validate_selection("models/yolov8n.pt", ROOT, "YOLOv8n")
        self.assertEqual((info["architecture_family"], info["architecture_scale"]), ("YOLOv8", "n"))

    def test_contradictory_architecture_is_rejected_not_loaded(self):
        with self.assertRaisesRegex(ModelRejected, "Architecture mismatch"):
            validate_selection("models/yolov8n.pt", ROOT, "YOLOv8s")

    def test_incompatible_class_metadata_is_still_refused_first(self):
        with self.assertRaisesRegex(ModelRejected, "Incompatible"):
            validate_selection("models/yolov8n-person-track.pt", ROOT, "YOLOv8n")

    def test_no_architecture_keeps_original_behaviour(self):
        info = validate_selection("models/yolov8n.pt", ROOT)
        self.assertTrue(info["compatible"])


if __name__ == "__main__":
    unittest.main()

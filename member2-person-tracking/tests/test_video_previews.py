"""Tests for the dashboard quality selector: preview lookup and playback choice."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import video_previews  # noqa: E402
from src.live_session import LiveSession  # noqa: E402

FIELDS = ["source_name", "original_path", "quality", "preview_path", "status", "error",
          "preview_resolution", "preview_fps", "preview_frames", "preview_duration_s"]


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})


class PreviewLookupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.manifest = self.root / "video_manifest.csv"
        preview = self.root / "outputs" / "dashboard_video_previews" / "720p" / "clip.mp4"
        preview.parent.mkdir(parents=True)
        preview.write_bytes(b"x" * 1234)
        self.preview_rel = "outputs/dashboard_video_previews/720p/clip.mp4"

    def tearDown(self):
        self._tmp.cleanup()

    def test_valid_converted_preview_is_offered(self):
        _write_manifest(self.manifest, [{
            "source_name": "clip.mp4", "quality": "720p", "status": "converted",
            "preview_path": self.preview_rel, "preview_resolution": "1280x720",
        }])
        found = video_previews.preview_for("clip.mp4", "720p", self.manifest, self.root)
        self.assertIsNotNone(found)
        self.assertEqual(found["resolution"], "1280x720")
        self.assertEqual(found["size_bytes"], 1234)

    def test_failed_status_is_never_offered(self):
        _write_manifest(self.manifest, [{
            "source_name": "clip.mp4", "quality": "720p", "status": "failed",
            "preview_path": self.preview_rel, "error": "decode failed",
        }])
        self.assertIsNone(video_previews.preview_for("clip.mp4", "720p", self.manifest, self.root))

    def test_missing_file_is_never_offered(self):
        _write_manifest(self.manifest, [{
            "source_name": "clip.mp4", "quality": "480p", "status": "converted",
            "preview_path": "outputs/dashboard_video_previews/480p/clip.mp4",
        }])
        self.assertIsNone(video_previews.preview_for("clip.mp4", "480p", self.manifest, self.root))

    def test_no_manifest_means_no_previews(self):
        self.assertIsNone(video_previews.preview_for("clip.mp4", "720p", self.root / "absent.csv", self.root))

    def test_unknown_quality_is_rejected(self):
        self.assertIsNone(video_previews.preview_for("clip.mp4", "1080p", self.manifest, self.root))

    def test_listing_defaults_to_original_when_no_preview_exists(self):
        clip = self.root / "clip.mp4"
        clip.write_bytes(b"not really a video")
        options = video_previews.source_options(clip, self.manifest, self.root)
        self.assertEqual(set(options), {"original"})
        self.assertTrue(options["original"]["path"] == clip)
        self.assertEqual(video_previews.summary_for_listing(clip)["default"], "original")


class PlaybackChoiceTests(unittest.TestCase):
    def _session(self):
        # Bypass __init__: it starts the live thread. _resolve_playback needs no runtime state.
        return object.__new__(LiveSession)

    def test_webcam_is_live_and_authoritative(self):
        playback = self._session()._resolve_playback("webcam", None)
        self.assertEqual(playback["quality"], "live")
        self.assertTrue(playback["authoritative"])

    def test_requested_preview_without_a_valid_file_fails_loudly(self):
        # No preview exists for this clip in the real outputs folder, so asking for one must fail.
        clip = ROOT / "outputs" / "sample_input.mp4"
        if not clip.exists():
            self.skipTest("outputs/sample_input.mp4 is not present")
        with self.assertRaisesRegex(ValueError, "No 720p HD preview exists"):
            self._session()._resolve_playback(clip, "720p")

    def test_original_is_always_authoritative_and_has_no_viewing_note(self):
        clip = ROOT / "outputs" / "sample_input.mp4"
        if not clip.exists():
            self.skipTest("outputs/sample_input.mp4 is not present")
        playback = self._session()._resolve_playback(clip, "original")
        self.assertEqual(playback["quality"], "original")
        self.assertTrue(playback["authoritative"])
        self.assertEqual(playback["note"], "")

    def test_default_without_preview_is_original(self):
        clip = ROOT / "outputs" / "sample_input.mp4"
        if not clip.exists():
            self.skipTest("outputs/sample_input.mp4 is not present")
        playback = self._session()._resolve_playback(clip, None)
        self.assertEqual(playback["quality"], "original")


if __name__ == "__main__":
    unittest.main()

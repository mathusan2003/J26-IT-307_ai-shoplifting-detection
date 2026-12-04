from __future__ import annotations

import unittest
from unittest.mock import patch

from src.train_yolo import select_device


class TrainYoloDeviceTests(unittest.TestCase):
    def test_auto_selects_first_cuda_device_when_available(self) -> None:
        with patch("src.train_yolo.torch.cuda.is_available", return_value=True):
            self.assertEqual(select_device(None), 0)

    def test_auto_selects_cpu_when_cuda_is_unavailable(self) -> None:
        with patch("src.train_yolo.torch.cuda.is_available", return_value=False):
            self.assertEqual(select_device(None), "cpu")

    def test_allows_explicit_cpu_without_cuda(self) -> None:
        with patch("src.train_yolo.torch.cuda.is_available", return_value=False):
            self.assertEqual(select_device("cpu"), "cpu")

    def test_rejects_explicit_gpu_when_cuda_is_unavailable(self) -> None:
        with patch("src.train_yolo.torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "cuda.is_available"):
                select_device("0")


if __name__ == "__main__":
    unittest.main()

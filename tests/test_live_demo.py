import unittest

from live_demo import parse_gpu_sample, peak_temperature


class GpuMonitorTests(unittest.TestCase):
    def test_parse_and_peak(self):
        a = parse_gpu_sample("NVIDIA GeForce RTX 3070, 35, 20, 1446, 27.83\n")
        b = parse_gpu_sample("NVIDIA GeForce RTX 3070, 68, 90, 3800, 125\n")
        self.assertEqual(a[0]["memory_used_mib"], 1446)
        self.assertEqual(peak_temperature([{"gpus": a}, {"gpus": b}]), 68)

    def test_unavailable_temperature_rejected(self):
        for invalid in ["", "GPU, N/A, 20, 1446, 27", "GPU, 170, 20, 1446, 27", "GPU, nan, 20, 1446, 27"]:
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                parse_gpu_sample(invalid)

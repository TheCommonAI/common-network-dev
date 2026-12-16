"""The GPU profiling script, dry-run on a tiny random Qwen3 on the CPU (no GPU needed)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from commonnet.bench import gpu_profile  # noqa: E402
from commonnet.tests.test_split import make_checkpoint  # noqa: E402


class GpuProfile(unittest.TestCase):
    def test_cpu_dry_run_writes_a_report_without_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt, out = os.path.join(tmp, "tiny"), os.path.join(tmp, "report.json")
            make_checkpoint(ckpt)
            code = gpu_profile.main(["--layers", "0-2", "--backend", "cpu", "--checkpoint", ckpt, "--steps", "5",
                                     "--profile-steps", "2", "--prefill", "4", "--batch", "5", "--out", out])
            self.assertEqual(code, 0)
            report = json.load(open(out))
        self.assertEqual(report["info"]["layers"], [0, 2])
        self.assertGreater(report["info"]["weight_bytes"], 0)
        self.assertEqual(report["timing"]["steps"], 5)
        self.assertEqual(report["timing"]["positions_per_step"], 5)
        self.assertGreater(report["timing"]["prefill_ms"], 0)
        self.assertGreater(report["timing"]["wall_ms_median"], 0)
        self.assertIn("top_by_cpu", report["profile"])
        self.assertNotIn("token", json.dumps(report).lower())

    def test_layers_are_parsed(self):
        self.assertEqual(gpu_profile.parse_layers("27-36"), (27, 36))

    def test_cuda_stream_events_report_elapsed_time(self):
        timing = {"wall_ms_median": 30.0, "gpu_event_ms_median": 8.0}
        lines = gpu_profile.verdict(timing, 1 * 2**30, 270.0)
        self.assertTrue(any("CUDA stream elapsed: 8.0 ms" in line for line in lines))
        self.assertTrue(any("estimated time to read the weights once" in line for line in lines))

    def test_cuda_stream_events_can_report_without_a_bandwidth_probe(self):
        timing = {"wall_ms_median": 9.0, "gpu_event_ms_median": 8.5}
        lines = gpu_profile.verdict(timing, 1 * 2**30, None)
        self.assertTrue(any("CUDA stream elapsed: 8.5 ms" in line for line in lines))


if __name__ == "__main__":
    unittest.main()

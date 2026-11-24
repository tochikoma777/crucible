"""GPU integration smoke. Disabled unless CRUCIBLE_GPU_TESTS=1."""

from __future__ import annotations

import os
import unittest

GPU_TESTS = os.environ.get("CRUCIBLE_GPU_TESTS") == "1"


@unittest.skipUnless(
    GPU_TESTS,
    "GPU integration disabled; run with CRUCIBLE_GPU_TESTS=1 and .venv/bin/python",
)
class GpuSmokeTest(unittest.TestCase):
    def test_bf16_matmul_on_cuda(self) -> None:
        import torch

        if not torch.cuda.is_available():
            self.fail("CRUCIBLE_GPU_TESTS=1 but torch.cuda.is_available() is False")
        left = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        result = left @ left
        self.assertEqual(tuple(result.shape), (256, 256))
        self.assertEqual(result.dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()

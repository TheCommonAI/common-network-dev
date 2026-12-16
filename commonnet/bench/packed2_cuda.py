"""Windows/Linux CUDA microbenchmark before enabling the experimental packed kernel.

Run with `python -m commonnet.bench.packed2_cuda`. No download or model required.
"""
import argparse
import statistics

import torch

from commonnet.backends.packed2 import PackedAffine2


def measure(fn, repeats):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=17408)
    p.add_argument("--cols", type=int, default=5120)
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    if args.rows < 1 or args.cols < 128 or args.cols % 128 or args.repeats < 1:
        raise SystemExit("invalid shape or repeat count")
    torch.manual_seed(123)
    # Random raw packed words avoid allocating an entire dense model projection.
    packed = torch.randint(-2**31, 2**31, (args.rows, args.cols // 16), dtype=torch.int32).view(torch.uint32)
    scales = torch.rand(args.rows, args.cols // 128, dtype=torch.float32).mul_(0.1).to(torch.bfloat16)
    biases = -scales
    layer = PackedAffine2(packed, scales, biases, device="cuda", dtype=torch.float16)
    print(torch.cuda.get_device_name(), f"projection {args.rows} x {args.cols}")
    for n in (1, 2, 4, 8):
        x = torch.randn(1, n, args.cols, device="cuda", dtype=torch.float16)
        layer.fused_cuda = False
        expected = layer(x)
        old = measure(lambda: layer(x), args.repeats)
        layer.fused_cuda = True
        actual = layer(x)
        torch.testing.assert_close(actual, expected, rtol=.02, atol=.125)
        new = measure(lambda: layer(x), args.repeats)
        print(f"{n} token(s): {old:.3f} ms tiled -> {new:.3f} ms fused ({old/new:.2f}x)", flush=True)


if __name__ == "__main__":
    main()

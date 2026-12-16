# Experimental packed Bonsai 27B CUDA backend

The original Bonsai 27B uses its original MLX-format affine 2-bit checkpoint on NVIDIA. CUDA keeps the packed weight bytes and scale/bias tensors resident. The default path decodes bounded row tiles for GEMM. Other models and Bonsai 2 retain their existing NF4 path.

For 32 layers at a model end the planner estimates 4.65 GiB (including fixed and endpoint allowances). Runtime overhead, KV state and CUDA allocator behavior vary. The desktop CUDA test is still required; do not claim measured VRAM or speed.

```powershell
common-dev join --model bonsai-27b --layers 32-64 --no-api
```

The opt-in fused CUDA kernel requires CuPy with NVRTC in the node's Python runtime. Benchmark it on the GPU before enabling it. The microbenchmark compares against tiled decoding in BF16 by default and fails if the fused kernel declines a test case.

```powershell
python -m commonnet.bench.packed2_cuda
$env:COMMONNET_PACKED2_CUDA = "1"
common-dev join --model bonsai-27b --layers 32-64 --no-api --foreground
```

The fused path handles up to eight input tokens per projection. A speculative verifier processes the last confirmed token plus the proposals, so draft lengths up to seven stay within that limit. Longer batches, including long prefills, use tiled decoding. Check greedy token parity through the full model in addition to projection-level tolerance.

For a Windows stage behind an existing private HTTPS reverse proxy, point the proxy at the node's loopback port. The join command uses the proxy as the signed peer endpoint and skips creating a Cloudflare quick tunnel. The local chat API stays disabled on this serving-only peer.

```powershell
common-dev join --model bonsai-27b --layers 32-64 --no-api --no-direct --advertise https://PEER.TAILNET.ts.net --listen-port 7471
```

Run the isolated stage profiler with the serving process stopped to avoid holding the weights twice. Use the same packed checkpoint and BF16 runtime for both runs. Start with `--batch 1` for decode and repeat with `--batch 5` for a four-proposal verifier. Compare cold prefill, warm forward latency, and allocated VRAM under load. The report includes the number of packed projections and whether they were configured for fusion. Run the projection microbenchmark first to check that CuPy and NVRTC can actually execute the kernel.

Legacy NF4 fallback (foreground, with the corresponding larger planning estimate):

```powershell
$env:COMMONNET_BONSAI_NF4 = "1"
common-dev join --model bonsai-27b --layers 32-64 --no-api --foreground
```

Unset the variable to return to the packed path. The chat client can use the original unpacked CPU tables; a serving-only peer does not need them. Unit tests: python -m unittest commonnet.tests.test_packed2.

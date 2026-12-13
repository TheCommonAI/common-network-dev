# Experimental packed Bonsai 27B CUDA backend

The original Bonsai 27B uses its original MLX-format affine 2-bit checkpoint on NVIDIA. CUDA keeps the packed weight bytes and scale/bias tensors resident; bounded row tiles are decoded to the compute dtype for GEMM. This is a memory-first torch CUDA implementation, not a fused kernel. Other models and Bonsai 2 retain their existing NF4 path.

For 32 layers at a model end the planner estimates 4.65 GiB (including fixed and endpoint allowances). Runtime overhead, KV state and CUDA allocator behavior vary. The desktop CUDA test is still required; do not claim measured VRAM or speed.

```powershell
common-dev join --model bonsai-27b --layers 32-64 --no-api
```

Legacy NF4 fallback (foreground, with the corresponding larger planning estimate):

```powershell
$env:COMMONNET_BONSAI_NF4 = "1"
common-dev join --model bonsai-27b --layers 32-64 --no-api --foreground
```

Unset the variable to return to the packed path. The chat client can use the original unpacked CPU tables; a serving-only peer does not need them. Unit tests: python -m unittest commonnet.tests.test_packed2.

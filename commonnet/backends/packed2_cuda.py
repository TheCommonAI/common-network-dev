"""Experimental fused CUDA GEMV for MLX affine 2-bit weights.

One warp computes an output row, decoding only four weights per lane in registers.
The same decoded weights are reused for up to eight speculative verification tokens.
CuPy provides NVRTC; tensor storage, allocation and stream ownership remain in torch.
"""
from functools import lru_cache

import numpy as np
import torch

MAX_BATCH = 8

# Generate dtype-specific code without casting metadata or allocating dense matrices.
_TYPES = {torch.float16: ("half", "__half2float(v)", "__float2half_rn(v)"),
          torch.bfloat16: ("unsigned short", "__uint_as_float((unsigned int)v << 16)", "to_bf16(v)"),
          torch.float32: ("float", "v", "v")}

_SOURCE = r'''
#include <cuda_fp16.h>
__device__ __forceinline__ unsigned short to_bf16(float v) {
    unsigned int bits = __float_as_uint(v);
    // Quiet NaNs, otherwise round to nearest even.
    if ((bits & 0x7fffffffU) > 0x7f800000U) return (bits >> 16) | 0x40U;
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}
@READERS@
extern "C" __global__ void affine2(const unsigned char* packed,
    const @S@* scales, const @Z@* biases, const @X@* x, @X@* y,
    int rows, int groups) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    constexpr int B = @BATCH@;
    const int width = groups * 128;
    float sum[B] = {0};
    for (int g = 0; g < groups; ++g) {
        const int group = row * groups + g;
        const unsigned int codes = packed[group * 32 + lane];
        const float s = read_s(scales[group]), z = read_z(biases[group]);
        const int offset = g * 128 + lane * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            // Round affine values to the same input dtype as the dense reference.
            const float w = read_x(write_x(__fadd_rn(__fmul_rn(float((codes >> (2*k)) & 3), s), z)));
            #pragma unroll
            for (int b = 0; b < B; ++b)
                sum[b] = fmaf(w, read_x(x[b * width + offset + k]), sum[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B; ++b) {
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            sum[b] += __shfl_down_sync(0xffffffffU, sum[b], offset);
        if (!lane) y[b * rows + row] = write_x(sum[b]);
    }
}
'''


@lru_cache(maxsize=64)
def _kernel(x_dtype, scale_dtype, bias_dtype, batch):
    import cupy as cp
    readers = []
    source = _SOURCE
    for key, dtype in (("X", x_dtype), ("S", scale_dtype), ("Z", bias_dtype)):
        typ, read, write = _TYPES[dtype]
        readers.append(f"__device__ __forceinline__ float read_{key.lower()}({typ} v) {{ return {read}; }}")
        if key == "X":
            readers.append(f"__device__ __forceinline__ {typ} write_x(float v) {{ return {write}; }}")
        source = source.replace(f"@{key}@", typ)
    source = source.replace("@READERS@", "\n".join(readers)).replace("@BATCH@", str(batch))
    return cp.RawKernel(source, "affine2", options=("--std=c++14",))


def _view(cp, tensor):
    """Byte view preserving torch lifetime, including BF16 without CuPy dtype support."""
    memory = cp.cuda.UnownedMemory(tensor.data_ptr(), tensor.nbytes, tensor, device_id=tensor.device.index)
    return cp.ndarray((tensor.nbytes,), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(memory, 0))


def forward(layer, x):
    """Return None for unsupported shapes/dtypes; CUDA errors are intentionally visible."""
    batch = x.numel() // layer.in_features
    if not 1 <= batch <= MAX_BATCH or any(t.dtype not in _TYPES for t in (x, layer.scales, layer.biases)):
        return None
    import cupy as cp
    x = x.contiguous()
    y = torch.empty((*x.shape[:-1], layer.out_features), device=x.device, dtype=x.dtype)
    device = x.device.index
    with cp.cuda.Device(device), cp.cuda.ExternalStream(torch.cuda.current_stream(x.device).cuda_stream, device_id=device):
        kernel = _kernel(x.dtype, layer.scales.dtype, layer.biases.dtype, batch)
        kernel(((layer.out_features + 3) // 4,), (128,),
               tuple(_view(cp, t) for t in (layer.packed, layer.scales, layer.biases, x, y)) +
               (np.int32(layer.out_features), np.int32(layer.in_features // 128)))
    return y

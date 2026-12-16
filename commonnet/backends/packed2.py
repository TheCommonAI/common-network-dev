"""MLX affine 2-bit weights on torch devices, without permanent dense weights.

A portable CUDA path: packed bytes stay resident; a bounded row tile is
dequantized and passed to the device's GEMM. No bitsandbytes re-quantization.
This is a memory-first implementation, not a fused CUDA kernel.
"""
from __future__ import annotations
import os
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

TILE_ROWS = 256

def is_affine2(reader):
    q = getattr(reader.config, "quantization", None) or {}
    return isinstance(q, dict) and q.get("bits") == 2 and q.get("group_size") == 128

def _read(reader, name):
    with safe_open(reader.weight_map[name], framework="pt", device="cpu") as f:
        t = f.get_tensor(name)
    reader.read_names.append(name)
    return t

class PackedAffine2(nn.Module):
    def __init__(self, words, scales, biases, *, device="cpu", dtype=torch.bfloat16):
        super().__init__()
        if words.ndim != 2 or words.dtype != torch.uint32:
            raise ValueError("expected a matrix of packed uint32 weights")
        rows, words_per_row = words.shape
        self.out_features, self.in_features = rows, words_per_row * 16
        if self.in_features % 128 or scales.shape != (rows, self.in_features // 128) or biases.shape != scales.shape:
            raise ValueError("invalid 2-bit affine scale/bias shape")
        if not scales.is_floating_point() or not biases.is_floating_point():
            raise ValueError("affine metadata must be floating-point")
        self.compute_dtype = dtype
        # Byte view is lossless, avoids CUDA's limited uint32 arithmetic support.
        self.register_buffer("packed", words.contiguous().view(torch.uint8).to(device), persistent=False)
        self.register_buffer("scales", scales.to(device), persistent=False)
        self.register_buffer("biases", biases.to(device), persistent=False)
        self.register_buffer("shifts", torch.tensor([0,2,4,6], dtype=torch.uint8, device=device),persistent=False)
        self.scales = self.scales.contiguous()
        self.biases = self.biases.contiguous()
        self.fused_cuda = self.packed.is_cuda and os.environ.get("COMMONNET_PACKED2_CUDA", "0") == "1"

    @classmethod
    def from_checkpoint(cls, reader, name, *, device, dtype):
        base = name.removesuffix(".weight")
        return cls(*(_read(reader, n) for n in (name, base+".scales", base+".biases")),device=device,dtype=dtype)

    @property
    def nbytes(self):
        return sum(t.numel()*t.element_size() for t in self.buffers())

    def _decode(self, packed, scales, biases, dtype):
        rows=packed.shape[0]
        codes = ((packed.unsqueeze(-1) >> self.shifts) & 3).reshape(rows,-1,128)
        # Compute affine arithmetic at fp32, cast at the same point as a dense torch linear.
        return (codes.float()*scales.float().unsqueeze(-1)+biases.float().unsqueeze(-1)).reshape(rows,self.in_features).to(dtype)

    def forward(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("packed linear input width mismatch")
        if self.fused_cuda:
            from commonnet.backends.packed2_cuda import forward
            result = forward(self, x)
            if result is not None:
                return result
        dtype=x.dtype
        return torch.cat([F.linear(x,self._decode(self.packed[a:a+TILE_ROWS],self.scales[a:a+TILE_ROWS],self.biases[a:a+TILE_ROWS],dtype))
                          for a in range(0,self.out_features,TILE_ROWS)],dim=-1)

    def embed(self, ids):
        shape=ids.shape
        # Only expand rows the caller requests, including a bounded temporary for long prompts.
        flat=ids.reshape(-1).long()
        rows=[]
        for a in range(0,flat.numel(),TILE_ROWS):
            ix=flat[a:a+TILE_ROWS]
            rows.append(self._decode(self.packed.index_select(0,ix),self.scales.index_select(0,ix),self.biases.index_select(0,ix),self.compute_dtype))
        return torch.cat(rows,dim=0).reshape(*shape,self.in_features)

class PackedEmbedding(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table=table
    def forward(self, ids):
        return self.table.embed(ids)

def load_affine_layer(reader, glob, factory, device, dtype):
    """Load MLX Qwen3.5 layers into transformers' layout; retain every 2-bit linear."""
    from commonnet.backends.hadamard_torch import plain_tensor
    with torch.device("meta"):
        layer=factory()
    prefix=f"{reader.prefix}layers.{glob}."
    replaced=set()
    for name, mod in list(layer.named_modules()):
        if not isinstance(mod,nn.Linear):
            continue
        weight=prefix+name+".weight"
        base=weight.removesuffix(".weight")
        if not reader.has(base+".scales"):
            # Small non-quantized projections remain dense when actually stored that way.
            continue
        new=PackedAffine2.from_checkpoint(reader,weight,device=device,dtype=dtype)
        if (new.in_features,new.out_features)!=(mod.in_features,mod.out_features):
            raise ValueError(f"{weight}: packed linear dimensions do not match")
        if mod.bias is not None:
            raise ValueError(f"{weight}: unexpected bias; refusing to drop it")
        parent,_,child=name.rpartition(".")
        setattr(layer.get_submodule(parent) if parent else layer,child,new)
        replaced.add(name+".weight")
    if not replaced:
        raise ValueError("no packed weights found in this affine 2-bit layer")
    state={}
    for key in layer.state_dict():
        if key in replaced:
            continue
        t=_read(reader,prefix+key)
        state[key]=plain_tensor(key,t.float()).to(device=device,dtype=dtype)
    layer.load_state_dict(state,strict=True,assign=True)
    return layer

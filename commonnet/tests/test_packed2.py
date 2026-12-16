import unittest
from unittest.mock import patch
import torch
from commonnet.backends.packed2 import PackedAffine2, PackedEmbedding
from commonnet.mesh.manifest import Manifest
from pathlib import Path

def example(rows=513,cols=256):
    g=torch.Generator().manual_seed(18)
    codes=torch.randint(0,4,(rows,cols),generator=g,dtype=torch.int64)
    words=(codes.reshape(rows,-1,16) << (2*torch.arange(16))).sum(-1).to(torch.uint32)
    scales=torch.rand(rows,cols//128,generator=g).to(torch.bfloat16)
    biases=-scales
    dense=(codes.float().reshape(rows,-1,128)*scales.float().unsqueeze(-1)+biases.float().unsqueeze(-1)).reshape(rows,cols)
    return words,scales,biases,dense

class Packed2Tests(unittest.TestCase):
    def test_linear_and_embedding(self):
        words,scales,biases,dense=example()
        layer=PackedAffine2(words,scales,biases,dtype=torch.float32)
        x=torch.randn(2,3,256)
        torch.testing.assert_close(layer(x),torch.nn.functional.linear(x,dense))
        ids=torch.tensor([[512,5,0,5]])
        torch.testing.assert_close(PackedEmbedding(layer)(ids),dense[ids])
        self.assertLess(layer.nbytes,dense.numel()*2/3)
        self.assertFalse(list(layer.parameters()))

    def test_manifest_packed_and_legacy(self):
        p=Path(__file__).resolve().parents[1]/'networks/bonsai-27b.json'
        m=Manifest.load(p)
        with patch.dict('os.environ',{'COMMONNET_BONSAI_NF4':'0'}):
            self.assertIn('mlx-2bit',m.repo('nf4'))
            self.assertAlmostEqual(m.window_gib(32,64,'nf4'),4.65)
        with patch.dict('os.environ',{'COMMONNET_BONSAI_NF4':'1'}):
            self.assertIn('unpacked',m.repo('nf4'))
            self.assertGreater(m.window_gib(32,64,'nf4'),7)
    @unittest.skipUnless(torch.cuda.is_available(),'requires NVIDIA CUDA')
    def test_cuda(self):
        words,scales,biases,dense=example()
        layer=PackedAffine2(words,scales,biases,device='cuda',dtype=torch.bfloat16)
        x=torch.randn(3,256,device='cuda',dtype=torch.bfloat16)
        torch.testing.assert_close(layer(x),torch.nn.functional.linear(x,dense.to('cuda',torch.bfloat16)),rtol=.02,atol=.1)
        self.assertTrue(layer.packed.is_cuda)

    @unittest.skipUnless(torch.cuda.is_available(), "requires NVIDIA CUDA")
    def test_fused_cuda_matches_dense_and_preserves_stream(self):
        import importlib.util
        if importlib.util.find_spec("cupy") is None:
            self.skipTest("requires CuPy NVRTC")
        words, scales, biases, dense = example(rows=517, cols=384)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with patch.dict("os.environ", {"COMMONNET_PACKED2_CUDA": "1"}):
                layer = PackedAffine2(words, scales, biases, device="cuda", dtype=dtype)
            self.assertTrue(layer.fused_cuda)
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for n in (1, 2, 4, 8, 9):
                    x = torch.randn(1, n, 384, device="cuda", dtype=dtype)
                    expected = torch.nn.functional.linear(x, dense.to("cuda", dtype))
                    actual = layer(x)
                    torch.testing.assert_close(actual, expected, rtol=.02, atol=.125)
            stream.synchronize()

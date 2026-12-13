import unittest
from unittest.mock import patch
from commonnet import node

class FixedBonsaiBudget(unittest.TestCase):
    def setUp(self):
        self.manifest, _ = node.resolve_network("bonsai-27b", [])
        self.hw = node.detect_hardware(system="Windows", nvidia=lambda: (6000, "RTX"))
    
    def test_explicit_packed_slice_can_use_spare(self):
        with patch.dict("os.environ", {"COMMONNET_BONSAI_NF4":"0"}):
            result = node.fixed_bonsai_budget(self.manifest, self.hw, (32,64))
            self.assertGreater(result.gib, self.hw.gib)
            self.assertGreaterEqual(result.gib, self.manifest.window_gib(32,64,"nf4"))
            self.assertLessEqual(result.gib, self.hw.free_vram_gib - .5)

    def test_reserve_bounded_and_user_cap_unchanged(self):
        with patch.dict("os.environ", {"COMMONNET_BONSAI_NF4":"0"}):
            self.assertEqual(node.fixed_bonsai_budget(self.manifest,self.hw,(0,64)),self.hw)
            self.assertEqual(node.fixed_bonsai_budget(self.manifest,self.hw,(32,64),True),self.hw)
            self.assertEqual(node.fixed_bonsai_budget(self.manifest,self.hw,None),self.hw)

    def test_unpacked_fallback_not_relaxed(self):
        with patch.dict("os.environ", {"COMMONNET_BONSAI_NF4":"1"}):
            self.assertEqual(node.fixed_bonsai_budget(self.manifest,self.hw,(32,64)),self.hw)

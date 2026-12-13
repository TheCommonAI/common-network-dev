import unittest
from types import SimpleNamespace
from commonnet.serve import draft_configuration, BONSAI_EXPERIMENTAL_DRAFT_REPOS

class BonsaiDraftConfig(unittest.TestCase):
    def setUp(self):
        self.manifest = SimpleNamespace(id="common-bonsai-27b-v1", model={"no_speculation": "incompatible original drafter"})

    def test_opt_out_preserves_disable(self):
        self.assertEqual(draft_configuration(self.manifest, {"COMMONNET_BONSAI_DRAFT":"0"}), ("incompatible original drafter", None, False))

    def test_default_requires_recurrent_rollback(self):
        reason, repos, rollback = draft_configuration(self.manifest, {})
        self.assertIsNone(reason)
        self.assertEqual(repos, BONSAI_EXPERIMENTAL_DRAFT_REPOS)
        self.assertTrue(rollback)

    def test_bonsai_2_default(self):
        self.manifest.id = "common-bonsai-2-27b-v1"
        self.assertEqual(draft_configuration(self.manifest, {}), (None, BONSAI_EXPERIMENTAL_DRAFT_REPOS, True))

    def test_other_models_unchanged(self):
        self.manifest.id = "common-bonsai-8b-v1"
        self.assertEqual(draft_configuration(self.manifest, {"COMMONNET_BONSAI_DRAFT":"1"}), ("incompatible original drafter", None, False))

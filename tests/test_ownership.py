import unittest,sys
from pathlib import Path
from importlib.util import find_spec
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_ownership import endpoint_identity


@unittest.skipUnless(find_spec("torch"),"Requires PyTorch")
class Ownership(unittest.TestCase):
    def setUp(self):
        import torch
        self.a=torch.nn.Parameter(torch.ones(8,4))
        self.model=SimpleNamespace(tok_embeddings=SimpleNamespace(weight=self.a),
                                   lm_head=SimpleNamespace(weight=self.a))

    def test_tied(self):
        self.assertEqual(endpoint_identity(self.model),"SHARED_PARAMETER")

    def test_copy(self):
        self.model.lm_head.weight=self.a.clone()
        self.assertEqual(endpoint_identity(self.model),"DISTINCT_PARAMETERS")

    def test_view(self):
        self.model.lm_head.weight=self.a.detach()
        self.assertEqual(endpoint_identity(self.model),"REVIEW")

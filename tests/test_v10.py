from importlib.util import find_spec
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from v10_notebook import build


class Portable(unittest.TestCase):
    def test_cells(self):
        for cell in build()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"cell","exec")

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
    def test_targets(self):
        from v10_run import describe,SIZES
        for kind in SIZES:
            for t in (50,150,500,1000):
                r=describe(kind,t)
                self.assertLess(abs(r["parameters"]/1e6/t-1),0.02)
                e=r["estimated_fsdp"]
                self.assertLess(e["optimized_calls"],e["base_calls"])
                self.assertLessEqual(e["decision"]["additional_padded_bytes_per_rank"],e["decision"]["budget_per_rank"])

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
    def test_unsupported(self):
        from v10_models import Decoder
        with self.assertRaises(ValueError):
            Decoder("llama",129,2)

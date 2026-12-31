from importlib.util import find_spec
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from v11_notebook import build
from v11_ties import sequential_ties
from planlock_v7 import optimize
from test_v6 import make


class Comparisons(unittest.TestCase):
    def test_notebook(self):
        for cell in build()["cells"]:
            if cell["cell_type"]=="code":
                compile("".join(cell["source"]),"cell","exec")

    def test_lexical(self):
        b=make(*[(f"layers.{i}",8,True) for i in range(13)])
        original=optimize(b,48)
        self.assertIn("layers.10",original["reshard_after_forward"])
        self.assertEqual(list(sequential_ties(b,48)["reshard_after_forward"]),["layers.0","layers.1","layers.2"])
        self.assertEqual(optimize(b,48),original)

    def test_preserve_objective(self):
        b=make(("layers.0",7,True),("layers.1",6,True),("layers.2",5,True))
        self.assertEqual(sequential_ties(b,22)["saved_input_bytes_per_rank"],11)

    @unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
    def test_real_shapes(self):
        from v11_dual import Decoder,plan,torch,SIZES
        for size in (500,1000):
            for name in SIZES:
                with torch.device("meta"):
                    net=Decoder(name,*SIZES[name][size])
                b=plan(net,name)
                units=b["plans"][0]["units"]
                budget=sum(u["events"][0]["output_bytes"] for u in units if u["reshard"])//2
                a=optimize(b,budget)
                c=sequential_ties(b,budget)
                self.assertEqual(a["saved_input_bytes_per_rank"],c["saved_input_bytes_per_rank"])
                self.assertEqual(a["saved_calls_per_rank"],c["saved_calls_per_rank"])
                self.assertEqual(list(c["reshard_after_forward"]),[f"layers.{i}" for i in range(len(net.layers)//2)])

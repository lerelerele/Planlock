from importlib.util import find_spec
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from test_v6 import make
from planlock_structural import check,select
from e0_map import template


class Structural(unittest.TestCase):
    def test_padding(self):
        def net(fmt):
            return make(*[(fmt.format(i),8,True) for i in range(15)])
        a,b = net("layers.{}"), net("layers.{:02d}")
        self.assertEqual(check(a,b)["decision"],"PASS")
        for model in (a,b):
            chosen = select(model,112)["reshard_after_forward"]
            self.assertEqual([int(x.split(".")[1]) for x in chosen],list(range(7)))

    def test_same_calls_more_bytes(self):
        self.assertEqual(check(make(("a",5,True)),make(("b",7,True)))["decision"],"REGRESSION")

    def test_reassignment(self):
        a,b = make(("a",8,True),("b",8,False)),make(("a",8,False),("b",8,True))
        self.assertEqual(check(a,b)["decision"],"REVIEW")

    def test_regroup(self):
        self.assertEqual(check(make(("<root>",8,True)),make(("b",8,True)))["decision"],"REVIEW")

    def test_rank_order(self):
        m = make(("a",8,True),("b",8,True))
        m["plans"][1]["units"].reverse()
        with self.assertRaises(ValueError):
            select(m,16)

    def test_axis_multiset(self):
        x = dict(producer_role="Norm",consumer_role="Attention",transition="AllGather",
                 producer_placement=[["tp","Shard(seq)"]],consumer_placement=[["tp","Replicate"]],
                 communication_group="tp",tensor_signature=[[["seq","S"],["batch","B"]],"f16","activation"])
        y = template(x)
        x["tensor_signature"][0].reverse()
        self.assertEqual(y,template(x))
        x["tensor_signature"][0].append(["seq","S"])
        self.assertNotEqual(y,template(x))

    @unittest.skipUnless(find_spec('torch'), 'Requires PyTorch')
    def test_v11_architectures(self):
        from v11_dual import Decoder,plan,torch,SIZES
        from copy import deepcopy
        for size in (500,1000):
            for name in SIZES:
                with torch.device("meta"):
                    a = plan(Decoder(name,*SIZES[name][size]),name)
                b = deepcopy(a)
                for u in b["plans"][0]["units"]:
                    if u["path"].startswith("layers."):
                        u["path"] = "layers.%02d" % int(u["path"].split(".")[1])
                self.assertEqual(check(a,b)["decision"],"PASS")
                cap = sum(u["events"][0]["output_bytes"] for u in a["plans"][0]["units"] if u["reshard"])//2
                def chosen(model):
                    return [int(k.split(".")[1]) for k in select(model,cap)["reshard_after_forward"]]
                self.assertEqual(chosen(a),chosen(b))

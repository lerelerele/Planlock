import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from e0_native_audit import e6


def rows(n=10):
    return [dict(producer_role="Norm",consumer_role="ColLinear",transition="AllGather",
                 producer_placement=[],consumer_placement=[],communication_group=str(i),
                 tensor_signature=[[["batch","B"]],"f16","activation"]) for i in range(n)]


class Limits(unittest.TestCase):
    def test_illegal_roles(self):
        for role in ("MoE","SharedExperts"):
            r=rows()
            r[0]["producer_role"]=role
            with self.assertRaises(ValueError):
                e6(r)

    def test_transition(self):
        r=rows()
        r[0]["transition"]="OpaqueTransition"
        self.assertTrue(e6(r)["E6a"][2])

    def test_both(self):
        r=rows()
        for i in (0,1):
            r[i].update(producer_role="Opaque",consumer_role="Opaque")
            self.assertEqual(e6(r)["E6b"][2],bool(i))

    def test_roles(self):
        r=rows()
        for i in range(6):
            r[i]["producer_role"]="Opaque"
            self.assertEqual(e6(r)["E6c"][2],i==5)

    def test_axis(self):
        r=rows()
        r[0]["tensor_signature"][0]=[["axis_opaque","B"]]
        self.assertFalse(e6(r)["E6d"][2])
        r[0]["producer_placement"]=[["tp","Shard(axis_opaque)"]]
        self.assertTrue(e6(r)["E6d"][2])
        r[0]["producer_placement"]=[]
        r[1]["tensor_signature"][0]=[["axis_opaque","S"]]
        self.assertTrue(e6(r)["E6d"][2])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            e6(rows(1)*2)
        r=rows()
        r[0]["tensor_signature"][0].append(["batch","B"])
        with self.assertRaises(ValueError):
            e6(r)

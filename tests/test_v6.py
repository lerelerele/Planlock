import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from planlock_v5 import bundle,SCOPE
from planlock_v6 import diagnose


def make(*items):
    plans=[]
    for rank in range(2):
        units=[]
        for path,size,again in items:
            ag=dict(op="AG",ranks=[0,1],input_bytes=size,output_bytes=2*size)
            rs=dict(op="RS",ranks=[0,1],input_bytes=2*size,output_bytes=size)
            units.append(dict(path=path,reshard=again,parameters=1,events=[ag]*(1+again)+[rs]))
        plans.append(dict(schema=4,scope=SCOPE,units=units,events=[e for u in units for e in u["events"]]))
    return bundle(plans,"experiment")


class Diagnosis(unittest.TestCase):
    def setUp(self):
        self.base=make(("block",16,False))
        self.after=make(("block",16,True))

    def test_same(self):
        self.assertEqual(diagnose(self.base,self.base)["decision"],"PASS")

    def test_savings(self):
        advice=diagnose(self.base,self.after)["suggestions"][0]
        self.assertEqual(advice["saved_input_bytes_per_rank"],16)
        self.assertIs(advice["try_reshard_after_forward"],False)

    def test_reverse(self):
        self.assertFalse(diagnose(self.after,self.base)["suggestions"])

    def test_split(self):
        result=diagnose(self.base,make(("block",8,False),("sub",8,False)))
        self.assertEqual(result["decision"],"REGRESSION")
        self.assertIn("try_action",result["suggestions"][0])

    def test_path_change(self):
        self.assertEqual(diagnose(self.base,make(("other",16,False)))["decision"],"REVIEW")

    def test_size_also_changed(self):
        self.assertFalse(diagnose(self.base,make(("block",24,True)))["suggestions"])

    def test_wrong_workload(self):
        self.after["workload"]="different"
        self.assertNotIn("suggestions",diagnose(self.base,self.after))

    def test_duplicate_path(self):
        with self.assertRaises(ValueError):
            diagnose(self.base,make(("a",8,False),("a",8,False)))

    def test_peer_disagreement(self):
        self.after["plans"][1]["units"][0]["path"]="other"
        with self.assertRaises(ValueError):
            diagnose(self.base,self.after)

    def test_bad_flag(self):
        self.after["plans"][0]["units"][0]["reshard"]=False
        with self.assertRaises(ValueError):
            diagnose(self.base,self.after)

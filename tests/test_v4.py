import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from planlock_v4 import event,compare
from v4_audit import check

class Inventory(unittest.TestCase):
    def setUp(self):
        self.a=event("AG",[0,1],32,64)
        self.b=event("RS",[0,1],64,32)

    def test_inventory_order_independent(self):
        self.assertTrue(compare([self.a,self.b],[self.b,self.a])["match"])

    def test_duplicate(self):
        self.assertFalse(compare([self.a],[self.a,self.a])["match"])

    def test_group(self):
        self.assertFalse(compare([self.a],[dict(self.a,ranks=[0,2])])["match"])

    def test_same_total_different_buffers(self):
        left=[self.a,self.a]
        right=[event("AG",[0,1],16,32),event("AG",[0,1],48,96)]
        self.assertFalse(compare(left,right)["match"])

    def test_type(self):
        self.assertFalse(compare([self.b],[dict(self.b,op="AR")])["match"])

    def test_missing_profiler(self):
        with self.assertRaises(ValueError):
            check({"events":[self.a]},dict(events=[self.a],profiler=[]),0)

    def test_output_size(self):
        self.assertFalse(compare([self.a],[dict(self.a,output_bytes=32)])["match"])

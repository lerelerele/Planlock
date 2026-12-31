import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from v8_audit import summarize


def sample(a,b):
    return dict(outputs_equal=True,gradients_equal=True,weights_equal=True,
                rows=[dict(base=a,optimized=b) if i%2==0 else dict(optimized=b,base=a) for i in range(20)])


class Timing(unittest.TestCase):
    def test_slowest_rank(self):
        result=summarize([sample(10,4),sample(5,8)])
        self.assertEqual(result["paired_reduction_pct"],20)
        self.assertEqual(result["wins"],20)

    def test_regression(self):
        self.assertEqual(summarize([sample(4,5)])["paired_reduction_pct"],-25)

    def test_bad_values(self):
        for v in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                summarize([sample(v,2)])

    def test_incomplete(self):
        r=sample(1,1)
        r["rows"].pop()
        with self.assertRaises(ValueError):
            summarize([r])

    def test_order(self):
        r=sample(10,12)
        r["rows"][1]=r["rows"][0]
        with self.assertRaises(ValueError):
            summarize([r])

    def test_failed_checks(self):
        r=sample(2,1)
        r["gradients_equal"]=False
        with self.assertRaises(ValueError):
            summarize([r])

import unittest
from test_v6 import make
from planlock_v7 import optimize


class Optimization(unittest.TestCase):
    def setUp(self):
        self.plan=make(("a",7,True),("b",6,True),("c",5,True),("d",2,False))

    def test_exact(self):
        result=optimize(self.plan,22)
        self.assertEqual(result["reshard_after_forward"],{"b":False,"c":False})
        self.assertEqual(result["saved_input_bytes_per_rank"],11)

    def test_zero(self):
        self.assertEqual(optimize(self.plan,0)["saved_calls_per_rank"],0)

    def test_small(self):
        self.assertEqual(optimize(self.plan,9)["saved_calls_per_rank"],0)

    def test_limit(self):
        with self.assertRaises(ValueError):
            optimize(self.plan,22,state_limit=1)

    def test_full(self):
        result=optimize(self.plan,100)
        self.assertEqual(result["saved_calls_per_rank"],3)
        self.assertEqual(result["additional_padded_bytes_per_rank"],36)

    def test_invalid_budget(self):
        for value in (True,-1,1.5):
            with self.assertRaises(ValueError):
                optimize(self.plan,value)

    def test_tie(self):
        result=optimize(make(("a",10,True),("b",5,True),("c",5,True)),20)
        self.assertEqual(result["saved_calls_per_rank"],2)

    def test_missing_peer(self):
        self.plan["plans"].pop()
        with self.assertRaises(ValueError):
            optimize(self.plan,30)

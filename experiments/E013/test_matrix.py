"""Protocol tests with a small synthetic inventory. No torch dependency."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from matrix import matrix, configuration
from report13 import audit, read, profile, frontier
from planlock_v4 import event, write
from planlock_v5 import bundle,SCOPE


def fixture():
    units=[]
    for i in range(11):
        n=(120 if i==0 else 100) if i<10 else 4
        events=[event("AG",[0,1],n//2,n)]*(1+(i<10))+[event("RS",[0,1],n,n//2)]
        units.append(dict(path=f"layers.{i}" if i<10 else "<root>",parameters=1,
                          reshard=i<10,events=events))
    p=dict(schema=4,scope=SCOPE,units=units,events=[e for u in units for e in u["events"]])
    return bundle([p,copy.deepcopy(p)],"test")


class MatrixTest(unittest.TestCase):
    def setUp(self):
        self.spec=fixture()
        self.c=configuration(self.spec,True,True,2,13041)
        self.p=self.c["plans"]

    def test_capacity(self):
        self.assertEqual(len(self.p),14)
        self.assertTrue(all(p["retained_bytes"]<=510 for p in self.p.values()))

    def test_conditions(self):
        self.assertEqual(len(matrix(self.spec,False)),7)
        self.assertEqual(self.p["compact"],self.p["torch_match"])
        self.assertEqual(self.p["early"]["saved_input_bytes"],self.p["late"]["saved_input_bytes"])
        self.assertFalse(self.p["replay"]["keep"])
        self.assertEqual(self.p["replay"]["recompute"],self.p["compact"]["recompute"])

    def test_balanced(self):
        a,b=self.c["orders"]
        self.assertEqual(set(a),set(self.p))
        self.assertEqual(a,b[::-1])

    def test_single_gpu_round_rejected(self):
        with self.assertRaises(ValueError):
            configuration(self.spec,True,True,1,1)

    def test_sweep(self):
        for i in range(1,7):
            choice=self.p[f"tail_r{i}"]
            self.assertEqual(choice["keep"],self.p["late"]["keep"])
            self.assertEqual(choice["recompute"],[f"layers.{j}" for j in range(i)])

    def test_wrong_units(self):
        for p in self.spec["plans"]:
            p["units"][8]["parameters"]=25
        with self.assertRaises(ValueError):
            matrix(self.spec,True)

    def test_dominance(self):
        def row(ms,mem,over=False):return dict(median_ms=ms,peak=mem,overruns=[1] if over else [])
        d=dict(base=row(100,50),faster=row(90,50),smaller=row(101,38),
               exceeds=row(30,40,True),torch_match=row(1,1))
        self.assertEqual(frontier(d),["faster","smaller"])


class CounterTest(unittest.TestCase):
    def setUp(self):
        self.spec=fixture()
        self.cfg=configuration(self.spec,True,True,2,1337)
        def record(rank,key):
            policy=self.cfg["plans"][key]
            events=[e for u in self.spec["plans"][rank]["units"]
                    for e in u["events"][int(u["path"] in policy["keep"]):]]
            checks={str(i):dict.fromkeys(("weights","gradients","exp_avg","exp_avg_sq"),"a"*64)
                    for i in (1,9,21)}
            return dict(policy=key,rep=0,rank=rank,backend="nccl",torch="test",device="test",
                        parameters=28342016,init="b"*64,checks=checks,
                        outputs=[dict(loss=1.,digest="c"*64) for _ in range(21)],ms=[1+rank]*12,
                        memory=[dict(peak_allocated=90,start_allocated=50,peak_reserved=110,increment=40) for _ in range(12)],
                        startup_allocated=110,startup_reserved=120,events=dict(fsdp=events,tp=[["op",4]]))
        self.refs=[record(i,"base") for i in (0,1)]
        self.rows=[record(i,"compact") for i in (0,1)]

    def evaluate(self):
        return profile(self.rows,self.refs,self.cfg,"compact",0,self.spec)

    def test_slowest_rank(self):
        self.assertEqual(self.evaluate()["median_ms"],2)
        self.assertEqual(self.evaluate()["calls"],27)

    def test_one_rank_peak(self):
        self.rows[1]["memory"][1].update(peak_allocated=91,increment=41)
        r=self.evaluate()["records"]
        self.assertEqual(r[0]["over"],[])
        self.assertEqual(r[1]["over"],["increment","peak_allocated"])

    def test_gradient_drift(self):
        self.rows[0]["checks"]["9"]["gradients"]="1"*64
        with self.assertRaises(ValueError):self.evaluate()

    def test_order_drift(self):
        self.rows[1]["rep"]=1
        with self.assertRaises(ValueError):self.evaluate()

    def test_nonfinite(self):
        self.rows[1]["ms"][0]=float("nan")
        with self.assertRaises(ValueError):self.evaluate()

    def test_changed_communication(self):
        self.rows[1]["events"]["fsdp"].pop()
        with self.assertRaises(ValueError):self.evaluate()

    def test_no_hidden_incomplete_run(self):
        self.rows[0]["memory"].pop()
        with self.assertRaises(ValueError):self.evaluate()


if __name__=="__main__":
    unittest.main()

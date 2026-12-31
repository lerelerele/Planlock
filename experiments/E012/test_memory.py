"""Policy, fail-closed validation and accounting tests. No GPU required."""
import copy
import unittest
from pathlib import Path
from planlock_v4 import event
from planlock_v5 import bundle,SCOPE
from planlock_memory import choose, exceeds, proposals
from audit_memory import peaks, audit, read, check_run


def synthetic():
    units=[]
    for i in range(11):
        name=f"layers.{i}" if i<10 else "<root>"
        n=120 if i==0 else (100 if i<10 else 4)
        events=[event("AG",[0,1],n//2,n)]*(1+(i<10))+[event("RS",[0,1],n,n//2)]
        units.append(dict(path=name,parameters=1,reshard=i<10,events=events))
    p=dict(schema=4,scope=SCOPE,units=units,events=[e for u in units for e in u["events"]])
    return bundle([p,copy.deepcopy(p)],"test")


class Guard(unittest.TestCase):
    def setUp(self):
        self.spec=synthetic()
        self.plans=proposals(self.spec)
        self.results={k:dict(policy=v,overruns=[],max_increment=96) for k,v in self.plans.items()}
        self.ref=dict(increment=96,peak_allocated=260,startup_allocated=250)

    def test_equal_cost(self):
        old,new=self.plans["legacy"],self.plans["compact"]
        self.assertEqual(new["keep"],[f"layers.{i}" for i in range(5,10)])
        self.assertEqual(old["retained_bytes"],new["retained_bytes"])
        self.assertEqual(new["saved_input_bytes"],250)
        self.assertEqual(self.plans["light"]["recompute"],[])

    def test_not_interchangeable(self):
        for p in self.spec["plans"]:
            p["units"][-2]["parameters"]+=1
        with self.assertRaises(ValueError):
            proposals(self.spec)

    def test_equality_passes(self):
        self.assertFalse(exceeds(self.ref,self.ref,True))
        self.assertEqual(choose(self.results),"compact")

    def test_one_byte(self):
        for field in self.ref:
            changed=dict(self.ref)
            changed[field]+=1
            self.assertEqual(exceeds(self.ref,changed,True),[field])

    def test_one_bad_gpu(self):
        self.results["compact"]["overruns"]=[dict(rank=1,rep=1,fields=["increment"])]
        self.assertEqual(choose(self.results),"light")

    def test_fallback_excludes_legacy(self):
        for k in ("compact","light"):
            self.results[k]["overruns"]=["fail"]
        self.assertEqual(choose(self.results),"base")

    def test_no_counter(self):
        with self.assertRaises((KeyError,ValueError)):
            exceeds(self.ref,{},True)
        with self.assertRaises(ValueError):
            exceeds(self.ref,dict(self.ref,increment=0),True)

    def test_peak_not_mean(self):
        samples=[dict(start_allocated=164,peak_allocated=164+i,peak_reserved=300,increment=i) for i in (80,97,90)]
        r=dict(memory=samples,startup_allocated=250,startup_reserved=300)
        cfg=dict(steps=3,gpu=True)
        self.assertEqual(peaks(r,cfg)["increment"],97)
        samples[0]["increment"]=1
        with self.assertRaises(ValueError):
            peaks(r,cfg)

    def test_real_e011_retention(self):
        path=Path(__file__).parent/"e011-gpu.json"
        if not path.exists():
            self.skipTest("E0.11 archive not embedded")
        d=read(path)
        self.assertEqual(d["paired_deltas"],24)
        self.assertEqual(d["delta"],d["policy"]["additional_padded_bytes_per_rank"])
        self.assertEqual(d["planlock_increment"]-d["base_increment"],53803520)

    def test_storage_vs_increment(self):
        a=dict(increment=10,peak_tracked=100)
        b=dict(increment=9,peak_tracked=101)
        self.assertEqual(exceeds(a,b,False),["peak_tracked"])

    def test_cold_peak(self):
        samples=[dict(start_allocated=165,peak_allocated=260,peak_reserved=320,increment=95)]*3
        r=dict(memory=samples,startup_allocated=251,startup_reserved=320)
        self.assertEqual(exceeds(self.ref,peaks(r,dict(steps=3,gpu=True)),True),["startup_allocated"])

    def test_reservation_separate(self):
        ref=dict(self.ref,peak_reserved=280)
        self.assertEqual(exceeds(ref,dict(self.ref,peak_reserved=300),True),[])

    def test_missing_step(self):
        with self.assertRaises(ValueError):
            peaks(dict(memory=[]),dict(steps=3,gpu=True))


DATA=Path(__file__).parent/"cpu01"

@unittest.skipUnless((DATA/"summary.json").exists(),"External CPU evidence")
class Actual(unittest.TestCase):
    def setUp(self):
        self.cfg=read(DATA/"config.json")
        self.spec=read(DATA/"plan.json")
        self.base=read(DATA/"0-base/rank0.json")
        self.c=read(DATA/"0-compact/rank0.json")

    def reject(self):
        with self.assertRaises(ValueError):
            check_run(self.c,self.base,self.cfg,"compact",0,0,self.spec)

    def test_rebuild(self):
        self.assertEqual(audit(DATA),read(DATA/"summary.json"))

    def test_no_missing_collective(self):
        self.c["events"]["fsdp"].pop()
        self.reject()

    def test_no_moment_drift(self):
        self.c["checks"]["1"]["exp_avg_sq"]="0"*64
        self.reject()

    def test_no_tp_change(self):
        self.c["events"]["tp"].pop()
        self.reject()

    def test_no_output_drift(self):
        self.c["outputs"][1]["loss"]+=.01
        self.reject()


STORAGE=Path(__file__).parent/"tracked"

@unittest.skipUnless((STORAGE/"summary.json").exists(),"External storage evidence")
class StorageEvidence(unittest.TestCase):
    def test_rebuild(self):
        self.assertEqual(audit(STORAGE),read(STORAGE/"summary.json"))

    def test_old_policy_not_eligible(self):
        selected=audit(STORAGE)["selected"]
        self.assertIn(selected,("base","compact","light"))

    def test_peak_consistency(self):
        cfg=read(STORAGE/"config.json")
        row=read(STORAGE/"0-compact/rank1.json")
        row["memory"][0]["increment"]+=1
        with self.assertRaises(ValueError):
            peaks(row,cfg)

    def test_no_hidden_overruns(self):
        result=audit(STORAGE)
        base=result["results"]["base"]["peaks"]
        actual=result["results"][result["selected"]]["peaks"]
        self.assertEqual(len(actual),2*result["rounds"])
        for a,b in zip(base,actual,strict=True):
            self.assertLessEqual(b["increment"],a["increment"])
            self.assertLessEqual(b["peak_tracked"],a["peak_tracked"])


if __name__=="__main__":
    unittest.main()


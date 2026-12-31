"""CPU-only tests for scheduling, offline replay, safety and qualification."""
from copy import deepcopy
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
from run22 import (LIBRARY, IO, FIELDS, ITEMS, switch, guard, settings, flags, parse, task,
                   digest, normalize, write, read)
from test_e021 import fixture
from export22 import export
from timing22 import summarize
from audit22 import check_run, paired, fixed, qualify, verify


def sample(name,j):
    b=switch(name,j)
    return dict(zip(FIELDS,(j,b,10000-1000*b,8000,2000,54,54*b,30,18*b,2*b,b,1),strict=True))


def trial(name):
    old,ref=fixture("check","plan")
    t=deepcopy(old)
    group="cross" if name in ("abba","baab") else "fixed"
    t.update(group=group,mode=name,library=LIBRARY)
    if group=="cross":
        j=0
        for row in t["rows"]:
            n=len(row["steps"])
            row["events"]=[sample(name,i) for i in range(j,j+n)]
            j+=n
    else:
        t["rows"].pop(0)
        for i,(r,item) in enumerate(zip(t["rows"],ITEMS[group],strict=True)):
            q,w=task(item)
            r.pop("steps")
            r.update(question=digest(q),answer=digest(w),canonical=digest(normalize(w)),
                     index=i,decode_ms=400 if name=="stock" else 360)
    return t,old,ref


class ReaderTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)
        self.log=self.path/"log"

    def test_schedule(self):
        self.assertEqual([switch("abba",i) for i in range(8)],[0,1,1,0]*2)
        for i in range(144):
            self.assertEqual(switch("abba",i)+switch("baab",i),1)

    def test_restore(self):
        with patch.dict(os.environ,{"PLANLOCK_IO":"previous","PLANLOCK_RESIDENT":"y"}):
            os.environ.pop("PLANLOCK_COUNTERS",None)
            with self.assertRaises(RuntimeError):
                with settings("stream"):
                    self.assertEqual(os.environ["PLANLOCK_IO"],"1")
                    self.assertEqual(os.environ["PLANLOCK_RESIDENT"],"7")
                    self.assertEqual(os.environ["PLANLOCK_COUNTERS"],"0")
                    raise RuntimeError
            self.assertEqual(os.environ["PLANLOCK_IO"],"previous")
            self.assertEqual(os.environ["PLANLOCK_RESIDENT"],"y")
            self.assertNotIn("PLANLOCK_COUNTERS",os.environ)

    def test_log(self):
        line="Planlock22 "+" ".join(f"{k}={v}" for k,v in sample("abba",1).items())+"\n"
        header="Planlock21 mode=7 counters=1\nPlanlock22 io=2\n8 threads, 32 pinned slots of 2 MiB\n"
        self.log.write_bytes((line+header+line).encode())
        flags(self.log,"abba")
        self.assertRaises(ValueError,flags,self.log,"baab")
        self.assertEqual(parse(self.log,len(line),1),[sample("abba",1)])
        self.assertRaises(ValueError,parse,self.log,0,1)
        self.log.write_bytes(header.replace("8 threads","4 threads").encode())
        self.assertRaises(ValueError,flags,self.log,"abba")

    def test_guard(self):
        for bad in ({"step":0},{"async":0},{"ok":0},{"us":0},{"wait":9000},
                    {"reorder":55},{"pieces":2},{"mixed":3},{"fast":True},{"hot":-1}):
            self.assertRaises(ValueError,guard,{**sample("abba",1),**bad},"abba",1)
        self.assertRaises(ValueError,guard,dict(sample("abba",0),fast=1),"abba",0)

    def test_match_prior(self):
        t,old,ref=trial("baab")
        check_run(t,"baab",old,ref)
        old["rows"][2]["steps"][1][1]+=1
        self.assertRaises(ValueError,check_run,t,"baab",old,ref)

    def test_match_bytes(self):
        t,old,ref=trial("abba")
        t["rows"][0]["events"][0]["pieces"]=60
        self.assertRaises(ValueError,check_run,t,"abba",old,ref)

    def test_missing_step(self):
        t,old,ref=trial("abba")
        t["rows"][0]["events"].pop()
        self.assertRaises(ValueError,check_run,t,"abba",old,ref)

    def test_reject_contaminated_control(self):
        t,old,ref=trial("stock")
        t["rows"][0]["events"]=[]
        self.assertRaises(ValueError,check_run,t,"stock",old,ref)

    def test_margins_and_version(self):
        for field in ("library","monitor"):
            t,old,ref=trial("stream")
            if field=="library":
                t["library"]="wrong"
            else:
                t["monitor"]["vram_free"]=0
            self.assertRaises(ValueError,check_run,t,"stream",old,ref)

    def test_pairing(self):
        a,b=[trial(k)[0]["rows"][1:] for k in ("abba","baab")]
        c=paired(a,b)
        self.assertAlmostEqual(c["reduction_pct"],10)
        self.assertEqual(c["step_wins"],52)
        self.assertEqual(c["wins"],4)
        self.assertEqual(c["stock"]["pieces"],c["stream"]["pieces"])
        self.assertRaises(ValueError,paired,a,a)
        b[0]["events"][1]["pieces"]-=1
        self.assertRaises(ValueError,paired,a,b)

    def test_fixed(self):
        a,b=[trial(k)[0]["rows"] for k in ("stock","stream")]
        z=fixed(a,b)
        self.assertAlmostEqual(z["decode_pct"],10)
        self.assertAlmostEqual(z["speed_pct"],100/9)
        self.assertTrue(z["matched"])
        for field in ("generated","cached_tokens","answer"):
            other=deepcopy(b)
            other[2][field]=0
            self.assertFalse(fixed(a,other)["matched"])

    def test_thresholds(self):
        c=dict(reduction_pct=5,wins=3)
        f=dict(matched=True,decode_pct=5,wins=3,wall_pct=-5)
        self.assertTrue(qualify(c,f))
        for bad in (dict(wins=2),dict(reduction_pct=4.99)):
            self.assertFalse(qualify({**c,**bad},f))
        for bad in (dict(wins=2),dict(matched=False),dict(decode_pct=4.99),dict(wall_pct=-5.01)):
            self.assertFalse(qualify(c,{**f,**bad}))

    def test_sensitivity(self):
        a,b=[trial(k)[0]["rows"][1:] for k in ("abba","baab")]
        c=summarize(a,b)
        self.assertEqual(c["stock"]["p95_us"],10000)
        self.assertEqual(c["stream"]["median_us"],9000)
        self.assertEqual(c["disk_misses"],52*6)
        b[0]["events"][1]["us"]=180000
        d=summarize(a,b)
        self.assertAlmostEqual(d["without_one"][0],10)
        self.assertLess(d["without_one"][1],0)

    def save_data(self):
        data=self.path
        (data/"E019"/"120b").mkdir(parents=True)
        (data/"E021").mkdir()
        for name in IO:
            t,old,ref=trial(name)
            write(data/(name+".json"),t)
        write(data/"E019"/"120b"/"selection.json",ref)
        write(data/"E021"/"check-plan.json",old)
        self.assertTrue(verify(data,data,save=True)["qualified"])
        return data

    def test_export(self):
        data=self.save_data()
        a,b=export(data,data,data)
        records=a.read_text(encoding="utf-8-sig").splitlines()
        detail=b.read_text(encoding="utf-8-sig").splitlines()
        self.assertEqual(len(records),19)
        self.assertEqual(len(detail),76)
        self.assertEqual(detail[1].split(";")[3],"abba")
        self.assertEqual(detail[2].split(";")[3],"baab")
        self.assertRaises(ValueError,export,data,data,data)

    def test_saved_verdict(self):
        data=self.save_data()
        report=read(data/"decision.json")
        report["qualified"]=False
        (data/"decision.json").unlink()
        write(data/"decision.json",report)
        self.assertRaises(ValueError,verify,data,data)


if __name__=="__main__":
    unittest.main()

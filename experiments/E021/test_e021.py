"""CPU-only tests for paired generation trials, per-step counters and cache audit."""
from pathlib import Path
import tempfile
import unittest
import os,json
from unittest.mock import patch
from run21 import (options,check_flags,steps,EXPERT,PROFILE,GROUPS,ORDER,LIBRARY,task,normalize,digest,
                   GIB,read,write,identity,validate_engine)
from audit21 import validate,compare,total,verify,BINARY,REVISION,SHA
from build21 import edit


def state():
    return dict(gpu="fixture",driver="mock",ram_total=32*GIB,ram_free=20*GIB,vram_total=16*GIB,
                vram_free=15*GIB,commit_free=40*GIB,temp=35,util=3)


def fixture(group,policy):
    rows=[]
    for i,item in enumerate(GROUPS[group]):
        q,ans=task(item)
        fixed=type(item)==int
        cached=0 if fixed or i<2 else 60
        count=23 if fixed else 13
        plan=policy=="plan"
        duration=400 if plan else 500
        rows.append(dict(question=digest(q),answer=ans if fixed else digest(ans),index=i,
                         canonical=digest(normalize(ans)),kind="completion" if fixed else "chat",
                         generated=count+1,finish="limit" if fixed else "stop",state=state(),
                         correct=True,prompt_tokens=80,cached_tokens=cached,evaluated_tokens=80-cached,
                         prompt_ms=120,decode_ms=duration,first_visible_ms=200,wall_ms=duration+180,
                         read_bytes=10*GIB,read_ops=300,
                         steps=[[15,6 if plan else 8,280] for _ in range(count)]))
    cache=dict(gpu_slots=811,host_slots=974,gpu_mib=10236.73,host_mib=12279.03,source_mib=58092.19,direct=True)
    env=dict(binary=BINARY,blob="sha256:"+SHA,manifest=REVISION,backend="Vulkan",
             batch=128,context=2048,threads=8)
    t=dict(group=group,policy=policy,profile=PROFILE,runtime=env,hardware=identity(state()),
           library=LIBRARY,load_ms=5000,rows=rows,cache=cache,ready=state(),
           before=[state() for _ in range(3)],monitor=dict(state(),max_temp=53,samples=6))
    ref=dict(results={PROFILE:dict(valid=True,cache=cache)},runtime=env,hardware=identity(state()))
    return t,ref


class Counters(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log=Path(tmp.name)/"test.log"
        self.header="1 I Planlock21 mode=7 counters=1\n"
        self.line=f"1 I Planlock21 step mode=7 gpu=7 disk=2 bytes={EXPERT*2} duplicate=87 fallback=0\n"
        self.log.write_bytes((self.header+self.line).encode())

    def test_read(self):
        check_flags(self.log,"plan",True)
        self.assertEqual([[7,2,87]],steps(self.log,len(self.header),1,"plan"))

    def test_wrong_mode(self):
        with self.assertRaises(ValueError):
            check_flags(self.log,"base",True)
        with self.assertRaises(ValueError):
            steps(self.log,0,1,"base")

    def test_missing(self):
        with self.assertRaises(ValueError):
            steps(self.log,0,2,"plan")

    def test_bad_values(self):
        for old,new in (("disk=2","disk=9"),("gpu=7","gpu=145"),("duplicate=87","duplicate=812"),
                        ("fallback=0","fallback=1"),(str(EXPERT*2),"0")):
            self.log.write_bytes(self.line.replace(old,new).encode())
            with self.assertRaises(ValueError):
                steps(self.log,0,1,"plan")

    def test_restore_options(self):
        with patch.dict(os.environ,{"PLANLOCK_COUNTERS":"x"}):
            os.environ.pop("PLANLOCK_RESIDENT",None)
            with self.assertRaises(RuntimeError):
                with options("plan",False):
                    self.assertEqual(os.environ["PLANLOCK_RESIDENT"],"7")
                    self.assertEqual(os.environ["PLANLOCK_COUNTERS"],"0")
                    raise RuntimeError
            self.assertNotIn("PLANLOCK_RESIDENT",os.environ)
            self.assertEqual(os.environ["PLANLOCK_COUNTERS"],"x")

    def test_unverified_binary(self):
        (self.log.parent/"llama.dll").write_bytes(b"fixture")
        with self.assertRaises(ValueError):
            validate_engine(self.log.parent,self.log.parent,"plan")

    def test_anchors(self):
        self.assertEqual(edit("abc","b","d"),"adc")
        for value in ("aaa","bb"):
            with self.assertRaises(ValueError):
                edit(value,"b","x")


class Review(unittest.TestCase):
    def test_rows(self):
        for group in ORDER:
            for policy in ORDER[group]:
                t,ref=fixture(group,policy)
                self.assertEqual(len(validate(t,group,policy,ref)),5)

    def test_invalid_steps(self):
        for key,value in (("steps",[]),("generated",7),("correct",False),
                          ("question",""),("answer",""),("decode_ms",0),("read_bytes",1)):
            t,ref=fixture("cal","base")
            t["rows"][0][key]=value
            with self.assertRaises(ValueError):
                validate(t,"cal","base",ref)

    def test_bad_resources(self):
        for where in ("before","monitor","ready"):
            t,ref=fixture("check","plan")
            (t[where][0] if where=="before" else t[where])["ram_free"]=100
            with self.assertRaises(ValueError):
                validate(t,"check","plan",ref)

    def test_step_weighting(self):
        t,_=fixture("cal","plan")
        rows=t["rows"]
        stats=total(rows)
        self.assertEqual(stats["steps"],4*23+13)
        self.assertEqual(stats["ram_hits"],stats["steps"]*9)
        self.assertEqual(stats["expert_bytes"],stats["steps"]*6*EXPERT)
        self.assertEqual(stats["tps"],stats["steps"]/2)

    def test_not_comparable(self):
        a,b=[fixture("check",p)[0]["rows"] for p in ("base","plan")]
        self.assertTrue(compare(a,b)["matched"])
        b[0]["steps"][1][0]+=1
        self.assertFalse(compare(a,b)["matched"])

    def test_result_and_replay(self):
        for bad in (None,"time","disk","answer"):
            with tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                for g in ORDER:
                    for p in ORDER[g]:
                        t,ref=fixture(g,p)
                        if g=="check" and p=="plan":
                            for r in t["rows"][1:]:
                                if bad=="time":
                                    r.update(decode_ms=560,wall_ms=800)
                                if bad=="disk":
                                    for step in r["steps"]:
                                        step[1]=9
                                if bad=="answer":
                                    r["answer"]=digest("different")
                        write(folder/f"{g}-{p}.json",t)
                path=folder/"selection.json"
                write(path,ref)
                self.assertEqual(verify(path,folder,save=True)["qualified"],bad is None)
                data=read(folder/"decision.json")
                data["qualified"]=not data["qualified"]
                (folder/"decision.json").write_text(json.dumps(data),encoding="utf-8")
                with self.assertRaises(ValueError):
                    verify(path,folder)


class StepTiming(unittest.TestCase):
    def test_partial_restore_is_not_generation(self):
        from timing21 import capture
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"test.log"
            data=dict(policy="plan",rows=[dict(steps=[[26,22,499]])])
            valid=f"1.28.619.274 I Planlock21 step mode=7 gpu=26 disk=22 bytes={22*EXPERT} duplicate=499 fallback=0\n"
            mixed=f"1.28.190.989 I Planlock21 step mode=7 gpu=9 disk=615 bytes={615*EXPERT} duplicate=501 fallback=0\n"
            log.write_text(mixed+valid,encoding="utf-8")
            with self.assertRaises(ValueError):
                capture(log,data)
            log.write_text(valid,encoding="utf-8")
            self.assertEqual([88619274],capture(log,data))

    def test_gaps_do_not_include_new_question(self):
        from timing21 import intervals,compare_gaps
        trial=dict(rows=[dict(steps=[[6,2,80],[4,2,73]],answer="x",decode_ms=6)]*2)
        clock=[1000,4700,30000000,30004400]
        self.assertEqual([[3700],[4400]],intervals(trial,clock))
        self.assertEqual(0,compare_gaps(trial,trial,clock,clock,[0,1])["median_difference_ms"])
        with self.assertRaises(ValueError):
            intervals(trial,[1,3,2,4])

    def test_repeat_separate(self):
        from audit21 import verify_repeat
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for g in ("cal","repeat"):
                for p in ("base","plan"):
                    t,ref=fixture(g,p)
                    write(folder/f"{g}-{p}.json",t)
            path=folder/"selection.json"
            write(path,ref)
            report=verify_repeat(path,folder,save=True)
            self.assertTrue(report["identical_steps"])
            self.assertEqual(184,report["pooled"]["plan"]["steps"])
            self.assertEqual(report,verify_repeat(path,folder))

    def test_unexpected_library(self):
        t,ref=fixture("check","base")
        with self.assertRaises(ValueError):
            validate(t,"check","base",ref,"1"*64)


    def test_complete_tables(self):
        from audit21 import verify_repeat
        from export21 import export
        from run21 import RUN_ORDER
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            for g,policies in RUN_ORDER.items():
                for p in policies:
                    trial,ref=fixture(g,p)
                    name=g+"-"+p
                    write(out/(name+".json"),trial)
                    count=sum(len(r["steps"]) for r in trial["rows"])
                    write(out/(name+"-clock.json"),list(range(1000,count*1000+1,1000)))
            selection=out/"selection.json"
            write(selection,ref)
            verify(selection,out,True)
            verify_repeat(selection,out,True)
            csvpath,steps=export(selection,out,out)
            with csvpath.open(encoding="utf-8-sig",newline="") as src:
                rows=list(csv.reader(src,delimiter=";"))
            self.assertEqual(len(rows),29)
            self.assertTrue(all(r[7]=="Sí" for r in rows[1:]))
            with steps.open(encoding="utf-8-sig",newline="") as src:
                entries=list(csv.reader(src,delimiter=";"))[1:]
            self.assertEqual(28,sum(r[-1]=="" for r in entries))


class ChatOnly(unittest.TestCase):
    def test_explicit_chat_only(self):
        from chat21 import chat_only
        group=dict(passed=True,whole=dict(matched=True),primary=dict(matched=True))
        decision=dict(qualified=False,groups=dict(check=group,cal=dict(passed=False,whole=dict(matched=True))))
        repeated=dict(repeat=dict(matched=True))
        self.assertIs(chat_only(decision,repeated),group["primary"])
        self.assertFalse(decision["qualified"])
        group["passed"]=False
        with self.assertRaises(ValueError):
            chat_only(decision,repeated)

    def test_bad_evidence_never_starts(self):
        from chat21 import interactive
        with tempfile.TemporaryDirectory() as tmp,patch("chat21.serve") as engine:
            with self.assertRaises(OSError):
                interactive(Path(tmp))
            engine.assert_not_called()

    def test_rejects_mismatched_lists(self):
        from chat21 import chat_only
        group=dict(passed=True,whole=dict(matched=True),primary=dict(matched=True))
        decision=dict(qualified=False,groups=dict(check=group,cal=dict(passed=False,whole=dict(matched=False))))
        with self.assertRaises(ValueError):
            chat_only(decision,dict(repeat=dict(matched=True)))


if __name__=="__main__":
    unittest.main()

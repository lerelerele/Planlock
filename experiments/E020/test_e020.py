"""Deterministic tests. No driver, server, weights or external network needed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import io
import json

from run20 import CASES, ORDER, PROFILE, digest, normalize, write
from inventory19 import GIB, MIB
from audit20 import audit, paired, check_trial, BINARY, SHA, REVISION
from asistente20 import choose
from routing20 import (LAYERS, ACTIVE, EXPERTS, EXPERT_BYTES, MATRIX_BYTES,
                       HEADER, RECORD, estimate, frames, sequences)
from native19 import chat
import struct
import hashlib


def state():
    return dict(gpu="fixture",driver="mock",ram_total=32*GIB,ram_free=20*GIB,
                vram_total=16*GIB,vram_free=15*GIB,commit_free=40*GIB,temp=45,util=3)


def fixture(group,policy):
    rows=[]
    for i,(prompt,expected) in enumerate(CASES[group]):
        cached=60 if i and policy=="reuse" else 0
        time=200 if cached else 500
        rows.append(dict(index=i,question=digest(prompt),answer=digest(expected),
                         canonical=digest(normalize(expected)),correct=True,prompt_tokens=80,
                         evaluated_tokens=80-cached,cached_tokens=cached,generated=10,
                         read_bytes=time*MIB,read_ops=4,first_visible_ms=time,
                         wall_ms=time+5,finish="stop",state=state()))
    hardware={k:state()[k] for k in ("gpu","driver","vram_total","ram_total")}
    runtime=dict(binary=BINARY,blob="sha256:"+SHA,manifest=REVISION,backend="Vulkan",
                 batch=128,context=2048,threads=8)
    cache=dict(direct=True,gpu_slots=811,host_slots=974,gpu_mib=10236.73,
               host_mib=12279.03,source_mib=58092.19)
    return dict(group=group,policy=policy,profile=PROFILE,ready=state(),
                before=[state()]*3,hardware=hardware,runtime=runtime,cache=cache,
                rows=rows,load_ms=2000,trace=group=="cal",monitor=dict(state(),max_temp=53,samples=6))


def suite(folder):
    for group in ORDER:
        for mode in ORDER[group]:
            t=fixture(group,mode)
            write(folder/(group+"-"+mode+".json"),t)
    return dict(results={PROFILE:dict(valid=True,cache=t["cache"])},
                runtime=t["runtime"],hardware=t["hardware"])


class TestPolicy(unittest.TestCase):
    def setUp(self):
        self.base=fixture("check","base")
        self.reuse=fixture("check","reuse")

    def test_independent_first(self):
        self.reuse["rows"][0]["read_bytes"]=3000*MIB
        decision=paired(self.base,self.reuse)
        self.assertTrue(decision["pass"])
        self.assertEqual(decision["read_bytes"]["paired_pct"],60)

    def test_output_mismatch(self):
        self.reuse["rows"][3]["answer"]=digest("different")
        self.assertFalse(paired(self.base,self.reuse)["pass"])

    def test_total_regression(self):
        for row in self.reuse["rows"]:
            row["wall_ms"]=900
        self.assertFalse(paired(self.base,self.reuse)["pass"])

    def test_cache_control(self):
        self.base["rows"][2].update(cached_tokens=4,evaluated_tokens=76)
        with self.assertRaises(ValueError):
            check_trial(self.base,"check","base")

    def test_no_reuse(self):
        self.reuse["rows"][2].update(cached_tokens=0,evaluated_tokens=80)
        self.assertFalse(paired(self.base,self.reuse)["pass"])

    def test_footprint(self):
        self.base["monitor"]["ram_free"]=100*MIB
        with self.assertRaises(ValueError):
            check_trial(self.base,"check","base")

    def test_corrupt(self):
        for key,value in [("prompt_tokens",81),("first_visible_ms",700),("finish","length"),
                          ("canonical",digest("wrong")),("read_ops",0),("index",6),("question",digest("other"))]:
            data=fixture("check","base")
            data["rows"][1][key]=value
            with self.assertRaises(ValueError):
                check_trial(data,"check","base")

    def test_automatic_and_reversible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"E019"
            (root/"120b").mkdir(parents=True)
            out=Path(tmp)/"E020"
            out.mkdir()
            ref=suite(out)
            write(root/"120b"/"selection.json",ref)
            write(out/"decision.json",audit(out,ref))
            self.assertEqual(choose(root,"chat")[:2],(PROFILE,PROFILE))
            self.assertEqual(choose(root,"ram")[:2],("ligero",None))
            self.assertEqual(choose(root,"anterior")[:2],(None,None))
            (out/"check-reuse.json").write_text("{}",encoding="utf-8")
            self.assertEqual(choose(root,"chat")[:2],(None,None))

    def test_preflight_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            ref=suite(out)
            path=out/"check-reuse.json"
            data=json.loads(path.read_text(encoding="utf-8-sig"))
            data["before"][1]["ram_free"]=12*GIB
            path.write_text(json.dumps(data),encoding="utf-8")
            with self.assertRaises(ValueError):
                audit(out,ref)

    def test_single_turn(self):
        out=[dict(choices=[dict(delta=dict(reasoning_content="hidden"),finish_reason=None)]),
             dict(choices=[dict(delta=dict(content="56"),finish_reason="stop")],
                  usage=dict(prompt_tokens=81,completion_tokens=12,prompt_tokens_details=dict(cached_tokens=60)),
                  timings=dict(prompt_n=21))]
        data=b"".join(b"data: "+json.dumps(x).encode()+b"\n" for x in out)+b"data: [DONE]\n"
        for flag in (False,True):
            with patch("native19.query",return_value=io.BytesIO(data)) as q:
                row,answer=chat("local","7 x 8",reuse_prefix=flag)
            body=q.call_args.args[2]
            self.assertEqual(body["messages"],[dict(role="user",content="7 x 8")])
            self.assertEqual(body["cache_prompt"],flag)
            self.assertEqual((row["cached_tokens"],row["evaluated_tokens"],answer),(60,21,"56"))


def trace_header():
    total=LAYERS*EXPERTS*EXPERT_BYTES
    return HEADER.pack(b"MCT1",LAYERS,ACTIVE,1,0,EXPERTS,LAYERS,*range(LAYERS),
                       1,1,total,total,128,3,*([MATRIX_BYTES]*3))


def block(n=LAYERS,ids=(0,1,2,3)):
    return b"".join(RECORD.pack(i,ACTIVE,len(ids))+struct.pack(f"<{len(ids)}i",*ids) for i in range(n))


class TestRoutes(unittest.TestCase):
    def test_decode_only(self):
        data=trace_header()+block(35)+block(36,(0,1,2,3)*2)+block()
        self.assertEqual(len(list(frames(data))),1)

    def test_bad_trace(self):
        for data in (b"BAD",trace_header()+block()[:-1],trace_header()+block(31),
                     trace_header()+block(36,(0,1,2,128)),trace_header()+block(36,(0,1,2,2))):
            with self.assertRaises(ValueError):
                list(frames(data))

    def test_count(self):
        data=trace_header()+block()
        trial=dict(rows=[dict(generated=3)],trace_bytes=len(data),trace_sha256=hashlib.sha256(data).hexdigest())
        with self.assertRaises(ValueError):
            sequences(data,trial)

    def test_never_learn_test(self):
        a,b=[next(frames(trace_header()+block(36,ids))) for ids in ((0,1,2,3),(4,5,6,7))]
        r=estimate([[a],[a],[b,b],[b,b]],64)
        self.assertEqual(r["predictions"]["previous_layer"]["issued"],0)
        self.assertEqual(r["predictions"]["frequency"]["useful"],0)
        self.assertFalse(r["live_prefetch"])


if __name__=="__main__":
    unittest.main()

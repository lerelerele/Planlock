"""Deterministic tests. No network, server, GPU or model files are required."""
from pathlib import Path
import tempfile
import struct
import unittest
import hashlib

from inventory19 import GIB,MIB,MODEL,tensors
from placement import predict,feasible,choose,budget
from mapping19 import native_plan,options,verify_placement
from bench19 import prompt,safe
from audit19 import same_output
from report19 import check
from native19 import args_for
from repack19 import name_for
from disk19 import spans


def fixture():
    other={"token_embd.weight":400*MIB,"output.weight":600*MIB,"output_norm.weight":20480}
    return dict(model=MODEL,max_context=32768,kv_bytes_per_token_per_layer=4096,
                layers=[256*MIB]*64,other=other,metadata_bytes=4096,
                bytes=64*256*MIB+sum(other.values())+4096)


def available():
    return dict(ram_total=32*GIB,ram_free=23*GIB,vram_total=16*GIB,vram_free=15*GIB,commit_free=40*GIB,
                util=1,temp=50,driver="test",gpu="test")


class Plans(unittest.TestCase):
    def setUp(self):
        self.info = fixture()
        self.state = available()

    def test_sizes(self):
        for i in range(66):
            p=native_plan(self.info,i)
            self.assertEqual(p["gpu_weights"]+p["ram_weights"]+4096,self.info["bytes"])
            self.assertEqual(p["gpu_kv"]+p["ram_kv"],512*MIB)

    def test_output_is_included(self):
        p=native_plan(self.info,45)
        self.assertEqual(p["repeating"],44)
        self.assertEqual(p["gpu_kv"],352*MIB)
        self.assertEqual(p["gpu_weights"],44*256*MIB+600*MIB+20480)

    def test_cpu_and_full(self):
        self.assertEqual(native_plan(self.info,0)["gpu_weights"],0)
        self.assertEqual(native_plan(self.info,65)["ram_weights"],400*MIB)

    def test_invalid(self):
        for count in (-1,66,2.1,True):
            with self.assertRaises(ValueError):
                native_plan(self.info,count)
        with self.assertRaises(ValueError):
            predict(self.info,16,32769)

    def test_allocations(self):
        b=budget([self.state]*3)
        plans=options(self.info,b)
        self.assertEqual(plans[0],"auto")
        for key in plans[1:]:
            p=native_plan(self.info,key)
            self.assertLessEqual(p["gpu_need"],b["vram_free"])
            self.assertLessEqual(p["ram_need"],b["ram_free"])

    def test_busy_or_short_memory(self):
        for fields in (dict(util=98),dict(vram_free=MIB),dict(ram_free=MIB),dict(commit_free=GIB),dict(temp=84)):
            state=dict(self.state,**fields)
            limits=budget([self.state,state,self.state])
            self.assertEqual(options(self.info,limits),[])
            self.assertEqual(choose(self.info,limits),[])

    def test_avoid_pressure(self):
        self.assertFalse(safe(dict(self.state,ram_free=300*MIB)))
        self.assertFalse(safe(dict(self.state,vram_free=300*MIB)))
        self.assertTrue(safe(self.state))

    def test_drift(self):
        with self.assertRaises(ValueError):
            budget([self.state,self.state,dict(self.state,driver="another")])

    def test_loaded_weights(self):
        record=dict(offloaded=[45,65],buffers=[dict(device="Vulkan0",mib=11864.02)])
        self.assertEqual(verify_placement(self.info,record,45)["repeating"],44)
        with self.assertRaises(ValueError):
            verify_placement(self.info,record,44)
        record["buffers"][0]["mib"]+=2
        with self.assertRaises(ValueError):
            verify_placement(self.info,record,"auto")

    def test_arguments(self):
        self.assertEqual(args_for(45)[-1],"45")
        self.assertIn("--moe-cache-host-mib",args_for("moe_tiers"))
        with self.assertRaises(ValueError):
            args_for("invalid")


class Data(unittest.TestCase):
    def test_local_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"tiny"
            head=b"GGUF"+struct.pack("<IQQ",3,1,0)+struct.pack("<Q",1)+b"x"+struct.pack("<IQIQ",1,8,0,0)
            p.write_bytes(head+b"\x00"*((-len(head))%32)+b"0"*32)
            start,rows=tensors(p)
            self.assertEqual(rows[0]["size"],32)
            self.assertEqual(rows[0]["offset"],start)
            p.write_bytes(b"XXGG")
            with self.assertRaises(ValueError):
                tensors(p)

    def test_names(self):
        self.assertEqual(name_for("blk.0.attn_out.weight"),"blk.0.attn_output.weight")
        self.assertEqual(name_for("blk.0.ffn_norm.weight"),"blk.0.post_attention_norm.weight")
        self.assertEqual(name_for("blk.0.attn_sinks"),"blk.0.attn_sinks.weight")

    def test_disk(self):
        info=dict(expert_count=2,active=1,layers=[1],bytes=65536,
                  expert_tensors=[dict(name="blk.0.down.weight",size=8192,shape=[32,2],offset=4128)])
        self.assertEqual(spans(info),spans(info))
        self.assertEqual(spans(info)[0][2],8192)
        info["bytes"]=1024
        with self.assertRaises(ValueError):spans(info)

    def test_outputs(self):
        a=dict(input_sha256="input",output_sha256="output",tokens=24)
        self.assertFalse(same_output(dict(rows=[a]),dict(rows=[dict(a,tokens=23)])))
        self.assertFalse(same_output(dict(rows=[a]),dict(rows=[dict(a,output_sha256="different")])))

    def setUp(self):
        state=available()
        self.cfg=dict(info=fixture(),resources=[state]*3)
        self.rows=[dict(index=i,input_sha256=hashlib.sha256(prompt(i).encode()).hexdigest(),
                        output_sha256="a"*64,tokens=24,eval_ms=2300,tps=24000/2300,
                        wall_ms=2700,ttft_ms=400,prompt_tokens=80,cached=0) for i in range(4)]
        self.trace=dict(key="auto",before=[state]*3,ready=state,resources=[state]*4,rows=self.rows,
                        load_ms=15000,placement=dict(offloaded=None,buffers=[]))

    def run_audit(self):
        return check(self.cfg,"auto",self.trace,[0,1,2,3])

    def test_decode(self):
        self.rows[0]["ttft_ms"]=1800
        result=self.run_audit()
        self.assertEqual(result["ttft_ms"],400)
        self.assertEqual(result["median_tps"],10)
        self.assertEqual(result["warm"],3)

    def test_altered_rate(self):
        self.rows[2]["tps"]=200
        with self.assertRaises(ValueError):self.run_audit()

    def test_altered_prompt(self):
        self.rows[1]["input_sha256"]="b"*64
        with self.assertRaises(ValueError):self.run_audit()

    def test_cached(self):
        self.rows[1]["cached"]=10
        with self.assertRaises(ValueError):self.run_audit()

    def test_short(self):
        self.trace["resources"].pop()
        self.rows.pop()
        self.assertFalse(self.run_audit()["valid"])


if __name__=="__main__":
    unittest.main()

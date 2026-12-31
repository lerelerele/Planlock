"""Small, deterministic fixtures. No network, installed model or GPU required."""
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fetch120
from gpt120 import allowed, fits_again, check_cache, expected, observe, PROFILES, review, MODEL, BINARY
from inventory19 import GIB, MIB
from monitor19 import critical
from native19 import args_for, chat, ExpertCache
from test_local import available
from bench19 import prompt


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.data = b"abcdefghij"
        self.part = self.folder/(fetch120.NAME+".part")
        self.chunks = self.folder/(fetch120.NAME+".chunks")

    def get(self, data, workers=2):
        offsets = []

        def fetch(start, end):
            offsets.append(start)
            return data[start:end+1]

        with patch.multiple(fetch120, SIZE=len(self.data), BLOCK=4,
                            SHA=sha256(self.data).hexdigest(), fetch=fetch):
            with contextlib.redirect_stdout(io.StringIO()):
                fetch120.download(self.folder, workers)
        return sorted(offsets)

    def test_partial_out_of_order(self):
        self.part.write_bytes(b"abcdBAD!")
        known = [str(n)+" "+sha256(self.data[n:n+4]).hexdigest() for n in (4,0)]
        self.chunks.write_text("\n".join(known+["broken"]))
        self.assertEqual(self.get(self.data), [4,8])
        self.assertEqual((self.folder/fetch120.NAME).read_bytes(), self.data)
        self.assertEqual(self.get(self.data), [])

    def test_digest_required(self):
        with self.assertRaises(ValueError):
            self.get(b"abcdefghix")
        self.assertFalse((self.folder/fetch120.NAME).exists())

    def test_range_required(self):
        class WrongRange(io.BytesIO):
            status = 200
        with patch.object(fetch120, "urlopen", return_value=WrongRange(b"wrong")):
            with self.assertRaises(ValueError):
                fetch120.fetch(0,4)


class LargeTests(unittest.TestCase):
    def test_gates(self):
        b = dict(available(),busy=False)
        self.assertTrue(all(allowed(n,b) for n in PROFILES))
        self.assertFalse(any(allowed(n,dict(b,busy=True)) for n in PROFILES))
        self.assertFalse(allowed("equilibrado",dict(b,ram_free=16*GIB)))
        self.assertTrue(allowed("ligero",dict(b,ram_free=16*GIB)))
        self.assertFalse(allowed("automatico",dict(b,commit_free=23*GIB)))
        self.assertTrue(critical(dict(b,vram_free=32*MIB)))
        self.assertFalse(critical(b))

    def test_desktop_reserve(self):
        before = dict(available(),busy=False,ram_free=20*GIB)
        low = dict(before,ram_free=2*GIB)
        self.assertFalse(fits_again("equilibrado",before,before,low))
        self.assertTrue(fits_again("equilibrado",dict(before,ram_free=21*GIB),before,low))
        self.assertTrue(fits_again("intermedio",before,before,dict(low,ram_free=5*GIB)))
        self.assertFalse(fits_again("intermedio",dict(before,busy=True),before,low))

    def test_arguments(self):
        self.assertEqual(args_for(ExpertCache(6144,2048)),args_for("moe_tiers"))
        self.assertEqual(args_for(PROFILES["automatico"]),
                         ["--moe-cache-fit","--fit-target","1536","--moe-cache-host-mib","8192"])
        for bad in (0,-1,True,"12"):
            with self.assertRaises(ValueError):
                ExpertCache(1024,bad)

    def test_chat_visible_only(self):
        stream = io.BytesIO()
        for delta, finish in [({"reasoning_content":"private"}, None), ({"content":"55"}, "stop")]:
            item = {"choices":[dict(delta=delta,finish_reason=finish)]}
            stream.write(b"data: "+json.dumps(item).encode()+b"\n")
        stream.write(b'data: {"choices":[],"usage":{"completion_tokens":9}}\ndata: [DONE]\n')
        stream.seek(0)
        with patch("native19.query",return_value=stream):
            stats, answer = chat("local","question")
        self.assertEqual(answer, "55")
        self.assertEqual(stats["generated"],9)
        self.assertEqual(stats["finish"],"stop")

    def test_log(self):
        lines = """I impl: Vulkan0 MoE cache size = 11257.88 MiB for 58092.19 MiB of host experts
I impl: Vulkan_Host MoE host cache size = 12279.03 MiB, 0.00 MiB of it pageable
I impl: 36 layers, mxfp4: 892 slots
I impl: 36 layers, host: 974 slots
opened with unbuffered I/O
reading the uploaded experts with direct I/O"""
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"test.log"
            log.write_text(lines)
            cache = observe(log)
        self.assertTrue(cache["direct"])
        self.assertEqual(cache["gpu_slots"],892)
        check_cache("equilibrado",cache)
        with self.assertRaises(ValueError):
            check_cache("equilibrado",dict(cache,gpu_slots=893))
        with self.assertRaises(ValueError):
            check_cache("equilibrado",dict(cache,direct=False))

    def example(self):
        state = available()
        info = dict(model=MODEL,manifest=fetch120.REVISION,blob="sha256:"+fetch120.SHA,
                    bytes=fetch120.SIZE,parameters=116829156672,tensors=687,
                    expert_tensors=216,expert_bytes=61073326080)
        cfg = dict(info,binary=BINARY,context=2048,batch=128,threads=8,backend="Vulkan",tokens=24)
        rows = [dict(index=i,input_sha256=sha256(prompt(i).encode()).hexdigest(),
                     output_sha256=expected(i),tokens=24,eval_ms=2300,tps=24000/2300,
                     server_tps=10,wall_ms=2700,ttft_ms=400,prompt_tokens=63,cached=0,
                     read_bytes=1000000,read_ops=4) for i in range(4)]
        cache = dict(direct=True,gpu_slots=892,host_slots=974,source_mib=58092.19,
                     gpu_mib=893*58092.19/4608,host_mib=974*58092.19/4608)
        return dict(key="equilibrado",info=info,runtime=cfg,mode="mmap",before=[state]*3,ready=state,
                    resources=[state]*4,rows=rows,load_ms=15000,placement=dict(offloaded=[37,37]),
                    cache=cache,monitor=dict(state,samples=6,max_temp=55),
                    chat=dict(correct=True,finish="stop",first_visible_ms=550,wall_ms=560,
                              read_bytes=1500000,read_ops=6,state=state))

    def test_cold_separate(self):
        data = self.example()
        data["rows"][0]["wall_ms"] = 9000
        self.assertEqual(review("equilibrado",data)["wall_ms"],2700)

    def test_reject_tampering(self):
        for key, subkey, value in [("cache","direct",False), ("chat","correct",False),
                                   ("runtime","binary","changed"), ("monitor","ram_free",80*MIB)]:
            data = self.example()
            data[key][subkey] = value
            with self.assertRaises(ValueError):
                review("equilibrado",data)
        data = self.example()
        data["rows"][1]["output_sha256"] = "0"*64
        with self.assertRaises(ValueError):
            review("equilibrado",data)


if __name__=="__main__":
    unittest.main()

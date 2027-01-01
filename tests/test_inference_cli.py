"""Offline checks for the inference CLI. No GPU, models, Ollama or network required."""

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from planlock import cli, engine, hardware, integrity, models, planner, provision, tuning, workloads
from planlock.compat import adapt


def tiny(path, *, arch="toy", blocks=3, sections=None, split=1, kind=0, extra=(), names=None):
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    def entry(key, t, value):
        return string(key) + struct.pack("<I", t) + value

    fields = [entry("general.architecture", 8, string(arch))]
    for key, v in {
        arch + ".block_count": blocks,
        arch + ".context_length": 4096,
        arch + ".rope.dimension_count": 64,
        "split.count": split,
    }.items():
        fields.append(entry(key, 4, struct.pack("<I", v)))
    for key, v in dict(extra).items():
        if isinstance(v, list):
            typ, code = (7, "?") if isinstance(v[0], bool) else (5, "i")
            fields.append(entry(key, 9, struct.pack(f"<IQ{len(v)}{code}", typ, len(v), *v)))
        else:
            fields.append(entry(key, 4, struct.pack("<I", v)))
    names = names or [f"blk.{i}.w" for i in range(blocks)]
    if sections:
        fields.append(
            entry(
                arch + ".rope.dimension_sections",
                9,
                struct.pack("<IQ", 5, len(sections)) + b"".join(struct.pack("<i", v) for v in sections),
            )
        )
    index = b"".join(string(n) + struct.pack("<IQIQ", 1, 8, kind, 32 * i) for i, n in enumerate(names))
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(names), len(fields)) + b"".join(fields) + index
    path.write_bytes(header + bytes(-len(header) % 32) + b"w" * (32 * len(names)))
    return path


def machine(devices=1, ram=21000, gpu=15000):
    dev = [hardware.Device(f"GPU{i}", f"card{i}", 16000, gpu) for i in range(devices)]
    return hardware.Host(
        "CPU",
        8,
        hardware.Memory(32000, ram, 36000),
        dev,
        [],
        False,
        {
            "--device",
            "--tensor-split",
            "--split-mode",
            "--moe-cache-host-mib",
            "--moe-cache-mib",
            "--cpu-moe",
            "--load-mode",
            "--fit",
        },
        "build 13815,",
        "engine",
    )


class Offline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        env = patch.dict(
            os.environ,
            {
                "PLANLOCK_HOME": str(self.root),
                "PLANLOCK_MODELS": str(self.root / "models"),
                "OLLAMA_MODELS": str(self.root / "ollama"),
            },
        )
        env.start()
        self.addCleanup(env.stop)
        self.model = models.inspect(tiny(self.root / "local file.gguf"))
        self.opts = dict(context=2048, limit=2, rounds=2, tokens=16)
        self.host = machine()

    def test_header_bounds(self):
        self.assertEqual(self.model.layers, (32, 32, 32))
        self.assertEqual(self.model.path, models.resolve(str(self.model.path)))
        for data in (
            b"",
            b"GGUF",
            b"ABCD",
            self.model.path.read_bytes()[:-32],
            struct.pack("<4sIQQQ", b"GGUF", 3, 20, 1, 1 << 60),
        ):
            self.model.path.write_bytes(data)
            with self.assertRaises(ValueError):
                models.inspect(self.model.path)

    def test_split_rejected(self):
        with self.assertRaisesRegex(ValueError, "un solo archivo"):
            models.inspect(tiny(self.model.path, split=2))

    def test_format_compatibility_copy_is_narrow_and_bit_exact(self):
        path = tiny(self.model.path, arch="qwen35", sections=[11, 11, 10])
        original = path.read_bytes()
        m = models.inspect(path)
        self.assertTrue(m.rope_offset)
        converted = adapt(m, self.host, lambda s: None)
        self.assertEqual(path.read_bytes(), original)
        self.assertNotEqual(converted.path, path)
        self.assertEqual(original[m.head :], converted.path.read_bytes()[converted.head :])
        self.assertEqual(converted.rope_offset, 0)
        self.assertEqual(adapt(m, self.host, lambda s: None), converted)
        for dims in ([11, 11, 9], [11, 11, 10, 0]):
            other = models.inspect(tiny(path, arch="qwen35", sections=dims))
            self.assertIs(adapt(other, self.host, lambda s: None), other)

    def test_exact_names_only(self):
        folder = self.root / "models" / "qwen4"
        folder.mkdir(parents=True)
        dst = tiny(folder / "custom-bf16.gguf")
        self.assertEqual(models.resolve("qwen4:custom-bf16"), dst)
        with self.assertRaises(LookupError):
            models.resolve("qwen4:custom-nvfp4")

    def test_ollama_manifest_and_adapter(self):
        top = self.root / "ollama"
        folder = top / "manifests/registry.ollama.ai/library/example"
        folder.mkdir(parents=True)
        (top / "blobs").mkdir()
        path = tiny(top / "blobs" / ("sha256-" + "a" * 64))
        layer = dict(
            mediaType="application/vnd.ollama.image.model",
            digest="sha256:" + "a" * 64,
            size=path.stat().st_size,
        )
        tag = folder / "test"
        tag.write_text(json.dumps(dict(layers=[layer])))
        self.assertEqual(models.resolve("example:test"), path)
        for host in ("hf.co", "huggingface.co"):
            other = top / "manifests" / host / "Someone/Toy-7B-GGUF/Q4_K_M"
            other.parent.mkdir(parents=True)
            other.write_bytes(tag.read_bytes())
            self.assertIn(f"{host}/someone/toy-7b-gguf:q4_k_m", models.catalog())
            self.assertEqual(models.resolve(f"{host}/Someone/Toy-7B-GGUF:Q4_K_M"), path)
        self.assertIsNone(models.ALIAS.fullmatch("other.co/someone/toy:q4"))
        tag.write_text(
            json.dumps(dict(layers=[layer, dict(mediaType="application/vnd.ollama.image.adapter")]))
        )
        self.assertNotIn("example:test", models.catalog())
        layer["digest"] = "../../unexpected"
        tag.write_text(json.dumps(dict(layers=[layer])))
        self.assertNotIn("example:test", models.catalog())

    def test_per_layer_memory_and_shared_word_table(self):
        # The layout of Gemma 4 12B: eight narrow heads in the sliding layers and one wide in the rest.
        arch, blocks = "gemma4", 48
        sliding = [i % 6 != 5 for i in range(blocks)]
        extra = {
            "attention.head_count": 16,
            "attention.head_count_kv": [8 if s else 1 for s in sliding],
            "attention.sliding_window_pattern": sliding,
            "attention.key_length": 512,
            "attention.value_length": 512,
            "attention.key_length_swa": 256,
            "attention.value_length_swa": 256,
        }
        names = ["token_embd.weight"] + [f"blk.{i}.w" for i in range(blocks)]
        options = dict(arch=arch, blocks=blocks, extra={f"{arch}.{k}": v for k, v in extra.items()})
        model = models.inspect(tiny(self.root / "g.gguf", names=names, **options))
        self.assertEqual(model.kv, 2 * (40 * 8 * 512 + 8 * 1 * 1024))
        self.assertEqual(model.tied, 32)
        model = models.inspect(tiny(self.root / "o.gguf", names=[*names, "output.weight"], **options))
        self.assertEqual((model.tied, model.output), (0, 32))
        # The real sizes, on a card with 14.85 GiB free: everything fits.
        real = replace(
            model, layers=(130 * models.MIB,) * blocks, size=7040 * models.MIB, output=0, tied=787 * models.MIB
        )
        plans = planner.candidates(replace(real, max_context=262144), machine(ram=22600, gpu=15206), 8192)
        self.assertEqual(plans[0].layers, 49)
        smaller = planner.candidates(replace(real, max_context=262144, tied=0), machine(ram=22600, gpu=15206), 8192)
        self.assertEqual(plans[0].gpu_need[0] - smaller[0].gpu_need[0], 787)

    @unittest.skipUnless(os.name == "nt", "Windows permissions")
    def test_workspace_files_are_not_private(self):
        def rules(path):
            text = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout
            return sorted(re.findall(r"[^\\\s:]+:(?:\([^)]*\))+", text))

        # self.root is private, so this needs an ordinary folder.
        home = Path(tempfile.gettempdir()) / f"planlock-{os.urandom(8).hex()}"
        home.mkdir()
        self.addCleanup(shutil.rmtree, home, True)

        def install(temp, name):
            (temp / "engine").mkdir()
            (temp / "engine/server.exe").write_bytes(b"x")
            (temp / "engine").rename(home / name)
            return rules(home / name), rules(home / name / "server.exe")

        (home / "plain").mkdir()
        (home / "plain/server.exe").write_bytes(b"x")
        plain = rules(home / "plain"), rules(home / "plain/server.exe")
        self.assertTrue(all(plain))
        with models.workspace(home) as temp:
            self.assertEqual(install(temp, "engine"), plain)
        # The control: the folders of tempfile are the ones that hide their content.
        with tempfile.TemporaryDirectory(dir=home) as temp:
            self.assertNotEqual(install(Path(temp), "private"), plain)

    def test_setup_repairs_an_incomplete_engine(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            z.writestr("llama-server.exe", b"new")
        raw = buffer.getvalue()
        target = self.root / "engine"
        target.mkdir()
        (target / "old.dll").write_bytes(b"old")
        found = target / "llama-server.exe"

        def locate():
            if not found.is_file():
                raise FileNotFoundError
            return found

        with (
            patch.object(provision, "paths", return_value=(self.root, self.root)),
            patch.object(provision, "locate", locate),
            patch.object(provision.platform, "machine", return_value="AMD64"),
            patch.object(provision, "os", SimpleNamespace(name="nt", environ={})),
            patch.object(provision, "SIZE", len(raw)),
            patch.object(provision, "EXPECTED", hashlib.sha256(raw).hexdigest()),
            patch.object(provision.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(raw)),
        ):
            self.assertEqual(provision.setup(), found)
            (aside,) = self.root.glob("engine-incompleto-*")
            self.assertEqual((aside / "old.dll").read_bytes(), b"old")
            self.assertFalse(list(self.root.glob("tmp-*")))
            with patch.object(provision, "locate", side_effect=FileNotFoundError):
                with self.assertRaisesRegex(RuntimeError, "antivirus"), patch.object(
                    provision.time, "time", return_value=1
                ):
                    provision.setup()

    def test_sparse_and_dense(self):
        M = models.MIB
        moe = replace(
            self.model,
            arch="gpt-oss",
            size=60000 * M + self.model.head,
            layers=(20000 * M,) * 3,
            output=0,
            expert_bytes=58000 * M,
            experts=128,
            active=4,
        )
        ps = planner.candidates(moe, self.host, 2048)
        self.assertTrue(ps and all(p.gpu_cache and p.ram_cache for p in ps))
        self.assertIn("--cpu-moe", ps[0].args(self.host.options))
        self.assertFalse(planner.candidates(moe, replace(self.host, options=set()), 2048))
        self.assertFalse(planner.candidates(replace(moe, arch="other"), self.host, 2048))

    def test_shared_memory_is_not_doubled(self):
        M = models.MIB
        dense = replace(self.model, size=12000 * M + self.model.head, layers=(4000 * M,) * 3)
        host = machine(ram=10000)
        self.assertTrue(planner.candidates(dense, host, 2048))
        self.assertFalse(planner.candidates(dense, replace(host, shared=True), 2048))

    def test_parallel_devices_and_cpu(self):
        plans = planner.candidates(self.model, machine(2), 2048)
        self.assertIn("--tensor-split", plans[0].args(machine(2).options))
        self.assertEqual(len(plans[0].devices), 2)
        (cpu,) = planner.candidates(self.model, machine(0), 2048)
        self.assertFalse(cpu.devices)
        self.assertIn("none", cpu.args({"--device"}))
        self.assertFalse(planner.candidates(self.model, machine(ram=500, gpu=500), 2048))
        with self.assertRaises(ValueError):
            planner.candidates(self.model, self.host, 8192)

    def test_parser(self):
        ds = hardware.devices("Available devices:\n  Vulkan0: GPU model (16000 MiB, 9000 MiB free)\n")
        self.assertEqual(ds, [hardware.Device("Vulkan0", "GPU model", 16000, 9000)])

    def test_cache_key(self):
        def key(h):
            return tuning.fingerprint(h, self.model, self.opts)

        initial = key(self.host)
        self.assertEqual(initial, key(machine(ram=20000, gpu=14500)))
        for new in [
            machine(2),
            replace(self.host, version="new"),
            replace(self.host, cpu="other"),
            replace(self.host, engine_id="new"),
            replace(self.host, nvidia=[["GPU", "bus", "driver", 9000, 49]]),
        ]:
            self.assertNotEqual(initial, key(new))
        self.assertNotEqual(
            initial, tuning.fingerprint(self.host, self.model, dict(self.opts, context=4096))
        )
        with self.model.path.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"a")
        self.assertNotEqual(initial, key(self.host))

    def test_lock_excludes_another_process_and_is_reusable(self):
        with tuning.reserve():
            with self.assertRaises(RuntimeError):
                tuning.reserve()
        tuning.reserve().close()

    def test_placement_readback(self):
        plan = planner.candidates(self.model, self.host, 2048)[0]
        log = self.root / "log"
        log.write_text(
            f"offloaded {plan.layers}/4 layers\nGPU0 model buffer size = 99 MiB\nGPU0 model buffer size = 1 MiB\n"
        )
        self.assertEqual(engine.placement(log, plan)["weights_mib"]["GPU0"], 100)
        with self.assertRaises(ValueError):
            engine.placement(log, replace(plan, layers=99))
        with self.assertRaises(ValueError):
            engine.placement(log, replace(plan, gpu_cache=6000))

    def test_plan_is_offline(self):
        with (
            patch.object(cli, "probe", return_value=self.host),
            patch.object(cli, "locate", return_value="engine"),
            patch.object(cli, "calibrate", side_effect=AssertionError),
            patch.object(cli, "pull", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()) as capture,
        ):
            self.assertEqual(cli.main([str(self.model.path), "--plan", "--json"]), 0)
            self.assertTrue(json.loads(capture.getvalue())["candidates"])
        self.assertFalse((self.root / "profiles").exists())

    def sample(self, plan, score=1, letter="a", text="b", names=workloads.WORKLOADS, **scores):
        uses = {}
        for name in names:
            n = scores.get(name, score)
            metrics = dict(first_ms=n, wall_ms=n * 10, prompt_tps=100, decode_tps=50 / n)
            r = dict(metrics, output=text * 64, prompt_tokens=9)
            uses[name] = dict(median=metrics, rows=[r, r])
        return dict(
            control=[letter * 64] * 2,
            workloads=uses,
            load_s=0.1,
            plan=plan.record(),
            placement={},
            cost_mib=dict(ram=1, commit=1),
        )

    def test_select_tamper_reuse_and_refresh(self):
        def fake(exe, host, m, p, opts):
            return self.sample(p, score=p.layers)

        def run(**kw):
            return tuning.calibrate(None, self.host, self.model, self.opts, lambda s: None, **kw)

        with (
            patch.object(tuning, "measure_plan", side_effect=fake) as trials,
            patch.object(tuning, "memory", return_value=self.host.ram),
        ):
            plan, row, data, used = run()
            self.assertFalse(used)
            self.assertEqual(len(data["results"]), 2)
            self.assertLess(plan.layers, data["results"][0]["plan"]["layers"])
            self.assertTrue(run()[3])
            self.assertEqual(trials.call_count, 2)
            self.assertFalse(run(refresh=True)[3])
            (path,) = (self.root / "profiles").glob("*.json")
            path.write_text("broken")
            self.assertFalse(run()[3])
            doc = json.loads(path.read_bytes())
            doc["content"]["results"][0]["plan"]["layers"] = 1337
            path.write_text(json.dumps(doc))
            self.assertFalse(run()[3])
            self.assertEqual(trials.call_count, 8)

    def test_rejects_mismatched_response(self):
        def different(exe, host, m, p, opts):
            return self.sample(p, score=p.layers, letter=str(p.layers))

        with (
            patch.object(tuning, "measure_plan", side_effect=different),
            patch.object(tuning, "memory", return_value=self.host.ram),
        ):
            _, _, data, _ = tuning.calibrate(None, self.host, self.model, self.opts, lambda s: None)
        self.assertEqual(len(data["results"]), 1)
        self.assertGreaterEqual(len(data["discarded"]), 1)

    def test_bad_cache_does_not_inject_arguments(self):
        plan = planner.candidates(self.model, self.host, 2048)[0]
        row = self.sample(plan)
        row["plan"]["devices"] = ["--server"]
        self.assertIsNone(tuning.best(dict(protocol=self.opts, results=[row]), [plan], self.host))

    def test_remembers_tiered_cache_when_headroom_improves(self):
        M = models.MIB
        moe = replace(
            self.model,
            arch="gpt-oss",
            size=60000 * M + self.model.head,
            layers=(20000 * M,) * 3,
            output=0,
            expert_bytes=58000 * M,
            experts=128,
            active=4,
        )
        start = machine(ram=17500)
        larger = machine(ram=22000)

        def run(host):
            with patch.object(tuning, "memory", return_value=host.ram):
                return tuning.calibrate(None, host, moe, self.opts, lambda s: None)

        with patch.object(
            tuning, "measure_plan", side_effect=lambda e, h, m, p, o: self.sample(p)
        ) as trials:
            p, _, _, fresh = run(start)
            self.assertFalse(fresh)
            self.assertNotEqual(p, planner.candidates(moe, larger, 2048)[0])
            self.assertEqual(p, run(larger)[0])
            self.assertEqual(trials.call_count, 2)
            self.assertNotIn(p, planner.candidates(moe, machine(ram=14000), 2048, [p.record()]))
            malformed = dict(p.record(), gpu_cache="--api-key")
            self.assertNotIn(p, planner.candidates(moe, larger, 2048, [malformed]))

    def test_remembers_dense_and_split_profiles(self):
        M = models.MIB
        model = replace(self.model, size=20000 * M + self.model.head, layers=(1000 * M,) * 20)
        for n in (1, 2):
            small = machine(devices=n, gpu=8000)
            larger = machine(devices=n, gpu=12000)
            p = planner.candidates(model, small, 2048)[0]
            self.assertNotIn(p, planner.candidates(model, larger, 2048))
            self.assertIn(p, planner.candidates(model, larger, 2048, [p.record()]))
            self.assertNotIn(
                p, planner.candidates(model, machine(devices=n, gpu=4000), 2048, [p.record()])
            )

    def test_answers_are_shown_or_explained(self):
        def item(finish=None, **delta):
            return dict(choices=[dict(delta=delta, finish_reason=finish)])

        def show(*items):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                engine.speak(items)
            return out.getvalue()

        with contextlib.redirect_stdout(io.StringIO()):
            usage = dict(usage=dict(prompt_tokens=5, completion_tokens=2), choices=[])
            self.assertEqual(engine.speak([item(content="Ho"), item("stop", content="la"), usage]), ("Hola", 7))
        think, text = item(reasoning_content="a ver"), item(content="Hola")
        self.assertEqual(show(text, item("stop")), "Hola\n")
        self.assertEqual(show(think, think, text, item("stop")), "(pensando…)\nHola\n")
        self.assertIn("Respuesta cortada", show(text, item("length")))
        for items, reason in (
            ((think, item("length")), "gastó todo el espacio pensando"),
            ((item("stop"),), "sin escribir nada"),
            ((text,), "antes de terminar"),
        ):
            with self.subTest(reason), self.assertRaisesRegex(engine.Unanswered, reason):
                show(*items)

    def test_a_model_with_a_short_context_is_not_compared(self):
        with (
            patch.object(cli, "probe", return_value=self.host),
            patch.object(cli, "locate", return_value="engine"),
            patch.object(cli.choice, "rivals", side_effect=AssertionError),
            patch.object(cli, "calibrate", side_effect=ValueError("fin")) as calibrate,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(cli.main([str(self.model.path), "--bench"]), 1)
        self.assertEqual(calibrate.call_args[0][3]["context"], 4096)

    def test_the_conversation_forgets_its_beginning_when_full(self):
        sent, said = [], []

        class Chat:
            limit = 10**9

            def chat(self, messages):
                size = sum(len(m["content"]) for m in messages)
                if size > self.limit:
                    raise engine.Rejected("HTTP 400")
                sent.append(len(messages))
                return "y" * 400, (size + 400) // 4

        talk = engine.Conversation(Chat(), 1000, said.append)
        for _ in range(8):
            talk.ask("x" * 400)
        self.assertEqual(sent[:2], [1, 3])
        self.assertTrue(said)
        self.assertLess(max(sent), 8)
        self.assertEqual({m["role"] for m in talk.messages[::2]}, {"user"})
        # The engine has the last word about what fits.
        talk.session.limit = 500
        talk.ask("z" * 400)
        self.assertEqual(sent[-1], 1)
        with self.assertRaises(engine.Rejected):
            talk.ask("z" * 600)

    def test_a_failed_answer_does_not_close_the_chat(self):
        asked = []

        class Chat:
            def chat(self, messages):
                asked.append([m["content"] for m in messages])
                if len(asked) == 1:
                    raise engine.Unanswered("sin respuesta")
                return "r" + messages[-1]["content"], 20

        said = []
        with patch("builtins.input", side_effect=["una", "dos", "tres", "/nueva", "cuatro", ""]):
            cli.talk(Chat(), 8192, type("Args", (), dict(ask=None))(), said.append)
        # The failed question is left out, the rest is remembered until a new conversation.
        self.assertEqual(asked, [["una"], ["dos"], ["dos", "rdos", "tres"], ["cuatro"]])
        self.assertIn("Planlock · sin respuesta", said)

    def test_interactive_confirmation_and_cancel(self):
        plan = planner.candidates(self.model, self.host, 2048)[0]
        row = self.sample(plan)
        row["placement"] = dict(weights_mib={"GPU0": 1})
        protocol = dict(self.opts, workloads=list(workloads.WORKLOADS))
        evidence = dict(key="signature", protocol=protocol, measured_at=10, results=[row], discarded=[])
        with (
            patch.object(cli, "probe", return_value=self.host),
            patch.object(cli, "locate", return_value="engine"),
            patch.object(cli, "calibrate", return_value=(plan, row, evidence, True)),
            patch.object(cli, "serve") as serve,
            patch.object(cli, "enough", return_value=True),
            patch.object(cli, "fingerprint", return_value="signature"),
            patch.object(cli.sys, "stdin") as stdin,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            stdin.isatty.return_value = True
            with patch("builtins.input", return_value="n"):
                self.assertEqual(cli.main([str(self.model.path)]), 0)
            serve.assert_not_called()
            serve.return_value.__enter__.return_value.chat.return_value = ("hola", 9)
            with patch("builtins.input", side_effect=["s", "hola", ""]):
                self.assertEqual(cli.main([str(self.model.path)]), 0)
            serve.return_value.__enter__.return_value.chat.assert_called_once_with([dict(role="user", content="hola")])
            stdin.isatty.return_value = False
            with patch("builtins.input", side_effect=AssertionError):
                self.assertEqual(cli.main([str(self.model.path)]), 0)
            serve.assert_called_once()

    def test_incomplete_stream_and_warmup(self):
        session = engine.Session(1, "dummy")
        with patch.object(session, "stream", return_value=iter([{"content": "x"}])):
            with self.assertRaises(ValueError):
                session.measure(0, 16)
        with patch.object(
            session,
            "stream",
            return_value=iter(
                [
                    {
                        "content": "x",
                        "stop": True,
                        "timings": dict(predicted_n=1, prompt_n=1, prompt_ms=1, predicted_ms=1),
                    }
                ]
            ),
        ):
            with self.assertRaises(ValueError):
                session.measure(0, 16)

    def test_failure_saves_no_winner(self):
        with (
            patch.object(tuning, "measure_plan", side_effect=RuntimeError("test")),
            patch.object(tuning, "memory", return_value=self.host.ram),
        ):
            with self.assertRaisesRegex(ValueError, "Ninguna prueba"):
                tuning.calibrate(None, self.host, self.model, self.opts, lambda s: None)
        self.assertFalse((self.root / "profiles").exists())

    def calibrate(self, fake, **kw):
        with (
            patch.object(tuning, "measure_plan", side_effect=fake) as trials,
            patch.object(tuning, "memory", return_value=self.host.ram),
        ):
            result = tuning.calibrate(None, self.host, self.model, self.opts, lambda s: None, **kw)
        return result, trials.call_count

    def test_each_profile_can_prefer_another_placement_without_measuring_again(self):
        def fake(exe, host, m, p, opts):
            full = p.layers == 4
            return self.sample(p, chat=1 if full else 2, codigo=5, documentos=9 if full else 3)

        (auto, _, data, _), trials = self.calibrate(fake)
        self.assertEqual((trials, len(data["results"])), (2, 2))
        chosen = {"auto": auto}
        for name in workloads.WORKLOADS:
            (chosen[name], _, _, cached), trials = self.calibrate(fake, profile=name)
            self.assertTrue(cached)
            self.assertEqual(trials, 0)
        self.assertEqual(chosen["chat"].layers, 4)
        self.assertLess(chosen["documentos"].layers, 4)
        # 1 * 5 * 9 against 2 * 5 * 3. Long uses must not hide the short ones.
        self.assertEqual(chosen["auto"], chosen["documentos"])
        self.assertEqual(cli.winners(data["results"], "balanced")["chat"], chosen["chat"].record())

    def test_reads_in_the_fastest_batch_that_fits(self):
        model = replace(self.model, step=4 * 300000)
        speed = {128: 5, 512: 9, 1024: 1, 2048: 2}

        def run(host=self.host, fake=lambda e, h, m, p, o: self.sample(p, score=speed[p.batch], names=o["workloads"]), **kw):
            with (
                patch.object(tuning, "measure_plan", side_effect=fake) as trials,
                patch.object(tuning, "memory", return_value=host.ram),
            ):
                result = tuning.calibrate(None, host, model, self.opts, lambda s: None, **kw)
            return result, [c.args[3].batch for c in trials.call_args_list]

        (plan, _, _, _), tried = run()
        self.assertEqual(tried, [128, 128, 512, 1024, 2048])
        self.assertEqual(plan.batch, 1024)
        self.assertIn("bloques de 1024", plan.label)
        self.assertEqual(cli.label(plan.record()), plan.label)
        # The saved profile is reused, and never trusted with other values.
        (again, _, _, cached), tried = run()
        self.assertEqual((again, cached, tried), (plan, True, []))
        for bad in (dict(batch=999), dict(batch="--api-key"), dict(gpu_need=[1])):
            saved = planner.candidates(model, self.host, 2048, [dict(plan.record(), **bad)])
            self.assertEqual({p.batch for p in saved}, {128})
        self.assertEqual(run(refresh=True, profile="chat")[1], [128, 128])
        # Without spare memory in the card, or if the answers change, the small batch stays.
        base = planner.candidates(model, self.host, 2048)[0]
        full = machine(gpu=base.gpu_need[0] + 100)
        self.assertEqual(set(run(full, refresh=True)[1]), {128})

        def different(e, h, m, p, o):
            return self.sample(p, score=speed[p.batch], letter="a" if p.batch == 128 else "b")

        (plan, _, data, _), tried = run(fake=different, refresh=True)
        self.assertEqual((plan.batch, tried[-1], len(data["discarded"])), (128, 512, 1))

    def test_the_first_long_input_is_not_measured(self):
        session = engine.Session(1, "dummy")
        session.load_s, session.placement, session.log = 1, {}, None
        session.watch = type("Watch", (), dict(low={}))()
        metrics = dict(wall_ms=1, prompt_tps=1, decode_tps=1, output="x")
        seen = []

        def workload(name, index, context, tokens=None):
            first = 9000 if name != "chat" and not any(n != "chat" for n in seen) else 10
            seen.append(name)
            return dict(metrics, first_ms=first)

        with (
            patch.object(session, "workload", side_effect=workload),
            patch.object(session, "measure", return_value=metrics),
        ):
            options = dict(self.opts, workloads=list(workloads.WORKLOADS))
            uses = engine.benchmark(session, options)["workloads"]
        self.assertEqual({u["median"]["first_ms"] for u in uses.values()}, {10})
        self.assertEqual(len(seen), 1 + 3 * self.opts["rounds"])

    def test_confirms_the_batch_in_use(self):
        plan = planner.widen(
            planner.candidates(self.model, self.host, 2048)[0], replace(self.model, step=4), 2048, 512
        )
        log = self.root / "log"
        text = f"offloaded {plan.layers}/4 layers\nGPU0 model buffer size = 99 MiB\n"
        log.write_text(text + "llama_context: n_ubatch      = 512\n")
        self.assertTrue(engine.placement(log, plan))
        for other in ("", "llama_context: n_ubatch      = 128\n"):
            log.write_text(text + other)
            with self.assertRaisesRegex(ValueError, "tamaño de lectura"):
                engine.placement(log, plan)

    def test_a_single_profile_measures_only_its_use(self):
        def fake(exe, host, m, p, opts):
            self.assertEqual(opts["workloads"], ["chat"])
            return self.sample(p, names=opts["workloads"])

        (_, _, data, _), trials = self.calibrate(fake, profile="chat")
        self.assertEqual(trials, 2)
        self.assertEqual(self.calibrate(fake, profile="chat")[1], 0)
        self.assertEqual(list(cli.winners(data["results"], "balanced")), ["chat"])

    def test_different_free_text_is_reported_but_not_discarded(self):
        def fake(exe, host, m, p, opts):
            return self.sample(p, text=str(p.layers))

        (_, _, data, _), _ = self.calibrate(fake)
        self.assertEqual(len(data["results"]), 2)
        self.assertEqual(tuning.differences(data["results"]), (6, 6))

    def test_messages_fit_every_context(self):
        for context in (256, 512, 2048, 8192, 131072):
            for name in workloads.WORKLOADS:
                texts = set()
                for index in range(3):
                    for ratio in (1.5, 3, 5):
                        text, output = workloads.message(
                            name, index, context, lambda s, r=ratio: int(len(s) / r) + 1
                        )
                        self.assertLess(len(text) / ratio + output, context)
                    texts.add(text)
                self.assertEqual(len(texts), 3)
        target, _ = workloads.budget("documentos", 8192)
        text, _ = workloads.message("documentos", 0, 8192, lambda s: len(s) // 3)
        self.assertGreater(len(text) // 3, target * 0.9)

    def test_weights_are_verified_in_full(self):
        path = tiny(self.root / "big.gguf", blocks=8000)
        model, log = models.inspect(path), []
        report = integrity.verify(model, log.append)
        self.assertEqual(report["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report["reference"], "propia")
        with patch.object(integrity, "sha256", side_effect=AssertionError):
            self.assertEqual(integrity.verify(model, log.append), report)
        with self.assertRaisesRegex(ValueError, "huella esperada"):
            integrity.verify(model, log.append, expected="0" * 64)
        # Damage a byte that the quick identity does not read and restore the dates it does.
        before = models.file_id(path)
        with path.open("r+b") as f:
            f.seek(path.stat().st_size // 2 + 100000)
            f.write(b"X")
        with patch.object(integrity, "file_id", return_value=before):
            self.assertEqual(integrity.verify(model, log.append), report)
            with self.assertRaisesRegex(ValueError, "corrupción"):
                integrity.verify(model, log.append, force=True)

    def test_ollama_digest_is_the_reference(self):
        path = tiny(self.root / "x")
        value = hashlib.sha256(path.read_bytes()).hexdigest()
        good = path.rename(self.root / ("sha256-" + value))
        report = integrity.verify(models.inspect(good), lambda s: None)
        self.assertEqual(report["reference"], "publicada")
        bad = tiny(self.root / ("sha256-" + "a" * 64))
        with self.assertRaisesRegex(ValueError, "huella esperada"):
            integrity.verify(models.inspect(bad), lambda s: None)

    def test_precision_must_match_the_name(self):
        for name, wanted in {
            "qwen4:35b-a3b-dflash2-nvfp4": "NVFP4",
            "C:\\models-f32\\qwen-bf16.gguf": "BF16",
            "model:7b-fp16": "F16",
            "model:7b-instruct-q4_K_M": "Q4_K",
            "gpt-oss:20b": None,
        }.items():
            self.assertEqual(integrity.requested(name), wanted)
        log = []
        nvfp4 = models.inspect(tiny(self.root / "n.gguf", kind=40))
        self.assertEqual(integrity.check_precision("m:nvfp4", nvfp4, False, log.append), {"NVFP4": 100})
        with self.assertRaisesRegex(ValueError, "BF16.*NVFP4"):
            integrity.check_precision("m:bf16", nvfp4, False, log.append)
        self.assertFalse(log)
        integrity.check_precision("m:bf16", nvfp4, True, log.append)
        integrity.check_precision("m:q4_k_m", nvfp4, False, log.append)
        self.assertEqual(len(log), 2)

    def test_verify_command_needs_no_engine(self):
        with (
            patch.object(cli, "locate", side_effect=AssertionError),
            contextlib.redirect_stdout(io.StringIO()) as capture,
        ):
            self.assertEqual(cli.main([str(self.model.path), "--verify", "--json"]), 0)
        self.assertEqual(json.loads(capture.getvalue())["precision"], {"F32": 100})

    def qwen(self, arch="qwen35moe", experts=16896, other=2560, active=8):
        M = models.MIB
        size = (experts + other) * M
        return replace(
            self.model,
            arch=arch,
            size=size + self.model.head,
            layers=(size // 40,) * 40,
            output=0,
            expert_bytes=experts * M,
            experts=256,
            active=active,
        )

    def test_qwen_moe_uses_the_three_memory_levels(self):
        def caches(model, **kw):
            plans = planner.candidates(model, machine(**kw), 2048)
            return [(p.gpu_cache, p.ram_cache) for p in plans if p.gpu_cache]

        for arch in ("qwen2moe", "qwen3moe", "qwen3next", "qwen35moe", "qwen4exp"):
            first, second = caches(self.qwen(arch))
            # Together both levels hold every expert when there is room for them.
            self.assertGreaterEqual(sum(first), 16896)
            self.assertLess(sum(second), sum(first))
        # Less free RAM leaves more experts on disk instead of discarding the cache.
        self.assertLess(caches(self.qwen(), ram=10000)[0][1], first[1])
        # A much larger model keeps the RAM limit.
        self.assertEqual(caches(self.qwen(experts=200000))[0][1], 12288)
        for other in (
            self.qwen(arch="llama"),
            self.qwen(arch="qwen3", experts=0),
            self.qwen(active=0),
        ):
            self.assertEqual(caches(other), [])

    def test_gpt_oss_keeps_its_measured_caches(self):
        def sizes(experts, count):
            m = replace(self.qwen("gpt-oss", experts=experts), experts=count, active=4)
            full = m.weights // models.MIB
            return planner.cache_sizes(m, planner.autocap(m), full)

        self.assertEqual(sizes(58000, 128), ((10240, 12288), (9216, 6144)))
        self.assertEqual(sizes(10800, 32), ((6144, 2048), (5120, 1024)))

    def test_load_failures_are_explained(self):
        text = (
            "0.1 E llama_model_load: error loading model: tensor 'blk.0.ffn_gate_exps.weight' of type "
            "nvfp4 requires a weight scale, but it is missing; re-convert the model\n"
        )
        error = engine.load_error(text, 1)
        self.assertIsInstance(error, engine.Incompatible)
        self.assertIn("re-convert", str(error))
        memory = engine.load_error("error loading model: unable to allocate Vulkan0 buffer\n", 1)
        self.assertNotIsInstance(memory, engine.Incompatible)
        self.assertIn("código 7", str(engine.load_error("", 7)))

    def test_cache_counters(self):
        loaded = "I llama_moe_cache: direct I/O: 2041.88 MiB read\n"
        used = (
            "I llama_moe_cache: ubatch <= 8: hits = 900, misses = 100 (0 on the CPU), hit rate = 90.00%, "
            "uploaded = 1.00 MiB\n"
            "I llama_moe_cache: ubatch  > 8: hits = 50, misses = 50 (0 on the CPU), hit rate = 50.00%, "
            "uploaded = 1.00 MiB\n"
            "I llama_moe_cache: device misses: host hits = 120, host misses = 30, fallback experts = 0, "
            "host hit rate = 80.00%; disk: reads = 30, read = 512.50 MiB\n"
        )
        self.assertIsNone(engine.cache_use("MoE cache size = 2048.00 MiB"))
        self.assertEqual(engine.cache_use(loaded)["hits"], 0)
        self.assertEqual(
            engine.cache_use(loaded + used),
            dict(hits=950, misses=150, ram_hits=120, disk_reads=30, disk_mib=512.5),
        )
        log = self.root / "log"
        session = engine.Session(1, "dummy")
        session.load_s, session.placement, session.log = 1, {}, log
        session.watch = type("Watch", (), dict(low={}))()
        options = dict(self.opts, workloads=["chat"])
        row = dict(self.sample(planner.candidates(self.model, self.host, 2048)[0]))
        answer = row["workloads"]["chat"]["rows"][0]
        with patch.object(session, "complete", return_value=answer), patch.object(
            session, "call", return_value=dict(tokens=[1], prompt="x")
        ):
            log.write_text(loaded)
            with self.assertRaisesRegex(ValueError, "no la utilizó"):
                engine.benchmark(session, options)
            log.write_text(loaded + used)
            self.assertEqual(engine.benchmark(session, options)["cache_use"]["hits"], 950)
            session.log = None
            self.assertIsNone(engine.benchmark(session, options)["cache_use"])

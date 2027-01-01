"""Offline checks for the external engines, with a stand-in launcher that starts a child server."""

import contextlib
import io
import json
import os
import subprocess
import sys
import time
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from planlock import choice, cli, compare, external, hardware, planner
from tests import test_inference_compare as base
from tests import test_inference_cli
from tests.test_inference_cli import machine

# The comparison needs a context of 8192.
tiny = partial(test_inference_cli.tiny, extra={"toy.context_length": 32768})
ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = '''
import json, os, subprocess, sys
from http.server import ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, ROOT)
here = Path(__file__).parent
args = sys.argv[1:]
setup = json.loads((here / "setup.json").read_text())
if args == ["--list-models"]:
    print("\\n".join(f"  {m:28s} toy, context 8192" for m in setup["models"]))
    print("  roto                         toy  [falta el archivo]")
elif "--dry-run" in args:
    if setup.get("refuse"):
        sys.exit("polystrata serve: " + setup["refuse"])
    opts = ["--max-context", str(setup.get("context", 8192))]
    opts += ["--kv", args[args.index("--kv") + 1]] if "--kv" in args else ["--kv=q8_0"]
    print(json.dumps(dict(config=dict(args=opts))))
elif args[:2] == ["models", "list"] and "--installed" in args:
    rows = [dict(id=m, component_status="present", source_config=str(here / "modelo.json"),
                 context_tokens=setup.get("context", 8192)) for m in setup["models"]]
    print(json.dumps(dict(models=rows + [dict(id="roto", component_status="missing_or_invalid")])))
elif "--plan" in args:
    if setup.get("refuse"):
        print(json.dumps(dict(ok=False, error=dict(message=setup["refuse"]))))
        sys.exit(5)
    print(json.dumps(dict(plan=dict(engine_argv=["--model", setup["file"], "--kv", "int8"]))))
elif args[0] == "models":
    state = here / "loaded"
    tries = here / "tries"
    if args[1] == "load" and setup.get("refusal") and not tries.exists():
        tries.write_text("")
        sys.exit(json.dumps(dict(error=setup["refusal"]), indent=2))
    if args[1] == "load":
        state.write_text(args[2])
        sys.exit()
    tag = setup.get("tag") or ("Ready" if state.exists() else "Unloaded")
    rows = [dict(modelId=m, servingState=dict(profile=dict(contextLength=setup.get("context", 32768))),
                 acquisitionState=dict(_tag="External", installation=dict(installedBytes=1),
                 residencyState=dict(_tag=tag, failure=dict(message="sin memoria")))) for m in setup["models"]]
    print(json.dumps(dict(preparation=dict(discovery=dict(complete=True)), models=rows,
                          unsupported=setup.get("unsupported", []))))
elif args[0] in ("serve", "--artifact") or args[0].endswith(".ninfer"):
    (here / "seen.json").write_text(json.dumps(dict(args=args, profile=os.getenv("STRATA_PROFILE"),
        devices=os.getenv("NINFER_DEVICES"))))
    sys.exit(subprocess.call([sys.executable, __file__, "child", *args]))
else:
    from tests.test_inference_compare import Engine
    (here / "child.pid").write_text(str(os.getpid()))
    if setup.get("fail"):
        raise RuntimeError("sin memoria en la tarjeta")
    print(setup.get("log", ""), flush=True)
    port = args[args.index("--port") + 1] if "--port" in args else os.environ["MAGNITUDE_PORT"]
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Engine)
    key = os.environ["POLYSTRATA_API_KEY"]
    if "--api-key" in args:
        key = args[args.index("--api-key") + 1]
    if "--api-key-file" in args:
        key = Path(args[args.index("--api-key-file") + 1]).read_text()
    path = setup["path"] or args[2:3] and args[2]
    if "--model" in args:
        path = args[args.index("--model") + 1]
    server.setup = dict(key=key, path="pack/full" if "--config" in args else path, health=setup.get("health", True),
                        base=setup.get("base", ""), pause=setup.get("pause", 0.001))
    server.seen = []
    server.serve_forever()
'''


def alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        pass
    try:
        os.kill(pid, 0)
        return not Path("/proc").is_dir()
    except ProcessLookupError:
        return False


class ExternalTests(unittest.TestCase):
    cli = base.CompareTests.cli

    def setUp(self):
        base.CompareTests.setUp(self)
        self.launcher = self.root / "ps" / "polystrata.py"
        self.launcher.parent.mkdir()
        self.launcher.write_text(LAUNCHER.replace("ROOT", repr(str(ROOT))), encoding="utf-8")
        self.setup(models=["uno"])
        for p in (
            patch.object(external, "locate", return_value=[sys.executable, str(self.launcher)]),
            patch.object(external, "graphics", return_value=[]),
        ):
            p.start()
            self.addCleanup(p.stop)

    def setup(self, **values):
        text = json.dumps(dict(dict(models=[], path=None), **values))
        (self.launcher.parent / "setup.json").write_text(text)

    def stopped(self):
        pid = int((self.launcher.parent / "child.pid").read_text())
        limit = time.monotonic() + 10
        while alive(pid) and time.monotonic() < limit:
            time.sleep(0.05)
        self.assertFalse(alive(pid))

    def test_a_file_runs_with_full_precision_and_stops(self):
        weights = tiny(self.root / "toy.gguf")
        code, out, err = self.cli(str(weights), "--measure", "polystrata", "--rounds", "1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("PolyStrata detenido", out)
        self.stopped()
        seen = json.loads((self.launcher.parent / "seen.json").read_text())
        args = seen["args"]
        self.assertEqual(seen["profile"], "lossless")
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        row = compare.stored()[0][0]
        self.assertEqual(row["weights"]["source"], "confirmados")
        self.assertEqual(row["settings"], dict(kv="fp16", context=8192, images=False))
        self.assertIn("Memoria de la conversación · fp16", self.cli("--compare")[1])

    def test_installed_models(self):
        weights = tiny(self.root / "toy.gguf")
        self.setup(models=["uno"], path=str(weights))
        self.assertEqual(self.cli("--measure", "polystrata", "--rounds", "1")[0], 0)
        self.stopped()
        seen = json.loads((self.launcher.parent / "seen.json").read_text())
        self.assertNotIn("--kv", seen["args"])
        self.assertEqual(compare.stored()[0][0]["settings"]["kv"], "q8_0")
        self.setup(models=["uno", "dos"])
        self.assertIn("Elige uno con --served: uno, dos", self.cli("--measure", "polystrata")[2])
        for name in ("tres", "roto"):
            self.assertIn("no tiene ese modelo", self.cli("--measure", "polystrata", "--served", name)[2])
        self.setup()
        self.assertIn("no tiene modelos", self.cli("--measure", "polystrata")[2])

    def test_strata_uses_a_model_added_before(self):
        weights = tiny(self.root / "toy.gguf")
        other = tiny(self.root / "other.gguf")
        config = self.launcher.parent / "modelo.json"
        config.write_text(json.dumps(dict(args=["--model", str(weights)])))
        before = config.read_bytes()
        self.setup(models=["uno"], file=str(weights))
        for args in ((str(weights),), ()):
            code, _, err = self.cli(*args, "--measure", "strata", "--rounds", "1")
            self.assertEqual((code, err), (0, ""))
            self.stopped()
            row = compare.stored()[0][0]
            self.assertEqual(row["settings"], dict(kv="int8", context=8192))
            self.assertEqual(row["weights"]["source"], "confirmados")
            self.assertEqual(row["weights"]["file"], "toy.gguf")
            for file in compare.store().glob("*.json"):
                file.unlink()
        self.assertEqual(config.read_bytes(), before)
        self.assertIn("strata launch --model-path", self.cli(str(other), "--measure", "strata")[2])
        for values, reason in (
            (dict(context=4096), "contexto de 4096"),
            (dict(refuse="falta el motor"), "no puede abrirlo · falta el motor"),
        ):
            self.setup(models=["uno"], file=str(weights), **values)
            self.assertIn(reason, self.cli("--measure", "strata")[2])

    def test_basalt_opens_its_own_format(self):
        file = self.root / "toy.basalt"
        file.write_bytes(b"BASALTMF" + bytes(64))
        code, _, err = self.cli(str(file), "--measure", "basalt", "--rounds", "1")
        self.assertEqual((code, err), (0, ""))
        self.stopped()
        args = json.loads((self.launcher.parent / "seen.json").read_text())["args"]
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertEqual(args[args.index("--max-context") + 1], "8192")
        self.assertNotIn("--api-key", args)
        row = compare.stored()[0][0]
        self.assertEqual((row["weights"]["sha256"], row["weights"]["file"]), (None, "toy.basalt"))
        file.write_bytes(b"GGUF")
        self.assertIn("formato de Basalt", self.cli(str(file), "--measure", "basalt")[2])
        gguf = str(tiny(self.root / "toy.gguf"))
        self.assertIn("solo abre archivos .basalt", self.cli(gguf, "--measure", "basalt")[2])

    def sent(self):
        return json.loads((self.launcher.parent / "seen.json").read_text())

    def value(self, flag):
        return external.option(self.sent()["args"], flag)

    def test_engines_that_open_gguf(self):
        weights = tiny(self.root / "Qwen4-35B-A3B.gguf")
        for engine, health, kv in (
            ("seppia", dict(status="ok", ready=True), "bf16"),
            ("maya", dict(service="maya", loaded=True), "fp16"),
        ):
            with self.subTest(engine):
                self.setup(health=health)
                code, _, err = self.cli(str(weights), "--measure", engine, "--rounds", "1")
                self.assertEqual((code, err), (0, ""))
                self.stopped()
                self.assertEqual(self.value("--host"), "127.0.0.1")
                row = next(r for r in compare.stored()[0] if r["engine"].lower() == engine)
                self.assertEqual(row["settings"], dict(kv=kv, context=8192))
                self.assertTrue(row["weights"]["sha256"])
                if engine == "seppia":
                    self.assertEqual(self.value("--quant"), "dense=native,kv=bf16")
                    self.assertNotIn("--api-key", self.sent()["args"])
                else:
                    self.assertEqual((self.value("--model"), self.value("--kv")), ("qwen4moe", "f16"))
        other = str(tiny(self.root / "toy.gguf"))
        self.assertIn("Maya no admite este modelo", self.cli(other, "--measure", "maya")[2])

    def test_engines_with_their_own_format(self):
        adamant = self.root / "toy.basalt"
        adamant.write_bytes(b"BASALTMF" + bytes(64))
        ninfer = self.root / "toy.ninfer"
        ninfer.write_bytes(b"NINFER\0\3" + bytes(64))
        for engine, file, health, flag, kv in (
            ("adamant", adamant, dict(service="basalt", loaded=True), "--kv", "fp16"),
            ("ninfer", ninfer, dict(status="ok"), "--kv-quant", "bf16"),
        ):
            with self.subTest(engine):
                self.setup(health=health)
                code, _, err = self.cli(str(file), "--measure", engine, "--rounds", "1")
                self.assertEqual((code, err), (0, ""))
                self.stopped()
                self.assertEqual(self.value(flag), kv)
                wrong = str(tiny(self.root / "toy.gguf"))
                self.assertIn("solo abre archivos", self.cli(wrong, "--measure", engine)[2])

    def test_capy_uses_its_launchers(self):
        file = self.root / "qwen4_35b_a3b_nvfp4.ninfer"
        file.write_bytes(b"NINFER\0\3" + bytes(64))
        home = self.launcher.parent / "capy"
        (home / "bin").mkdir(parents=True)
        for name in ("serve-qwen4-35b.sh", "serve-tp2.sh"):
            (home / name).write_text("")
        new, old = ["NVIDIA GeForce RTX 5080", "", "", 1, 40], ["NVIDIA GeForce RTX 3080", "", "", 1, 40]
        folder = self.root / "clave"
        folder.mkdir()

        def prepare(name, *cards):
            env = dict(STRATA_API_KEY="x")
            with patch.object(external, "graphics", return_value=list(cards)):
                command = [str(home / "bin" / "ninfer-serve")]
                run, settings = external.capy(command, self.root / name, ["--port", 1], 8192, env, folder)
            return [str(a) for a in run], settings, env

        run, settings, env = prepare(file.name, old, new)
        self.assertEqual((env["NINFER_DEVICES"], env["CUDA_DEVICE_ORDER"]), ("1", "PCI_BUS_ID"))
        self.assertEqual(Path(run[0]).name, "serve-qwen4-35b.sh")
        self.assertEqual((external.option(run, "--tp"), settings["kv"]), ("1", "bf16"))
        run, _, env = prepare(file.name, new, new)
        self.assertEqual((env["NINFER_DEVICES"], external.option(run, "--tp")), ("0,1", None))
        for name, cards, reason in (
            (file.name, [old], "serie 50"),
            ("qwen3_8_27b_quasar.ninfer", [new], "dos tarjetas"),
            ("otro.ninfer", [new], "no reconoce"),
            ("qwen3_8_27b_gsq3.ninfer", [new], "le falta"),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, reason):
                prepare(name, *cards)

    def test_magnitude_loads_a_model_it_found(self):
        weights = tiny(self.root / "toy.gguf")
        common = dict(health=dict(ok=True), base="/inference")
        name = "local:toy-q4_k_m:" + external.magnitude_hash(weights)[:12]
        state = self.launcher.parent / "loaded"
        for args in ((str(weights),), (), ("--served", name)):
            self.setup(models=[name], **common)
            code, _, err = self.cli(*args, "--measure", "magnitude", "--rounds", "1")
            self.assertEqual((code, err), (0, ""))
            self.stopped()
            self.assertEqual(state.read_text(), name)
            state.unlink()
            row = compare.stored()[0][0]
            self.assertEqual(row["settings"], dict(kv="k8v4", context=32768))
            self.assertEqual(row["weights"]["source"], "confirmados" if args[:1] == (str(weights),) else "desconocidos")
            for file in compare.store().glob("*.json"):
                file.unlink()
        tries = self.launcher.parent / "tries"
        busy = dict(message="toy is still being assessed for this computer", code="model_not_ready")
        self.setup(models=[name], refusal=busy, **common)
        code, out, err = self.cli(str(weights), "--measure", "magnitude", "--rounds", "1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("aún está evaluando", out)
        self.assertEqual(compare.stored()[0][0]["settings"], dict(kv="k8v4", context=32768))
        state.unlink()
        tries.unlink()
        never = dict(message="It needs 40 GB", code="model_does_not_fit")
        self.setup(models=[name], refusal=never, **common)
        self.assertIn("no pudo cargarlo · It needs 40 GB", self.cli("--measure", "magnitude")[2])
        other = str(tiny(self.root / "other.gguf", blocks=4))
        for args, values, reason in (
            ((other,), dict(models=[name, "hf:uno/dos"]), "no ha encontrado este archivo"),
            (
                (other,),
                dict(models=[], unsupported=[dict(path=other, reasons=[dict(_tag="TiedOutputHead")])]),
                "no admite este modelo · TiedOutputHead",
            ),
            ((), dict(models=["uno", "dos"]), "Elige uno con --served"),
            ((), dict(models=["uno"], tag="Failed"), "sin memoria"),
            ((), dict(models=["uno"], tag="Ready", context=4096), "contexto de 4096"),
        ):
            with self.subTest(reason):
                self.setup(**values, **common)
                self.assertIn(reason, self.cli(*args, "--measure", "magnitude")[2])
                self.stopped()
        with self.assertRaisesRegex(ValueError, "no reconocida"), patch.object(
            external, "ask", return_value=(0, '{"models": []}', "")
        ):
            external.magnitude_ready(["x"], "", {}, {}, print)
        waiting = "Another Magnitude app is serving on this machine; this server will resume when it stops."
        self.setup(models=["uno"], log=waiting, **dict(common, health=None))
        self.assertIn("ya está abierto", self.cli("--measure", "magnitude")[2])
        self.stopped()

    def auto(self, *args, names=("polystrata",), pause=0.02, problem=None):
        """Run the whole command with a stand-in for Planlock's own engine."""
        host = machine()
        starts = []

        @contextlib.contextmanager
        def own(exe, model, host, plan, context):
            starts.append(context)
            with base.engine(key="k", pause=pause) as (server, _):
                def chat(messages):
                    print("responde llama.cpp")
                    return "x", 10

                yield SimpleNamespace(port=server.server_port, headers=dict(Authorization="Bearer k"), chat=chat)

        def calibrate(exe, host, model, options, *rest):
            if problem:
                raise ValueError(problem)
            plan = planner.candidates(model, host, 2048)[0]
            return plan, dict(placement=dict(weights_mib={}), measured_at=1), dict(results=[], measured_at=1, key="key", protocol={}), True

        with (
            patch.object(cli, "locate", return_value="engine"),
            patch.object(cli, "probe", return_value=host),
            patch.object(cli, "calibrate", side_effect=calibrate),
            patch.object(cli, "serve", own),
            patch.object(cli, "winners", return_value={}),
            patch.object(cli, "differences", return_value=(0, 0)),
            patch.object(cli, "render"),
            patch.object(cli, "enough", return_value=True),
            patch.object(cli, "fingerprint", return_value="key"),
            patch.object(external, "found", return_value=list(names)),
        ):
            code, out, err = self.cli(*args)
        return code, out, err, starts

    def test_chooses_the_engine_and_remembers_it(self):
        weights = str(tiny(self.root / "toy.gguf"))
        ask = (weights, "--ask", "hola", "--rounds", "2")
        code, out, err, starts = self.auto(*ask)
        self.assertEqual((code, err, starts), (0, "", [8192]))
        self.assertIn("Motor elegido · polystrata · es claramente el más rápido", out)
        self.assertIn("hola hola", out)
        self.stopped()
        rows = {r["engine"]: r for r in compare.stored()[0]}
        self.assertEqual(set(rows), {"polystrata", "llama.cpp"})
        # Nothing is measured again until an engine changes.
        code, out, _, starts = self.auto(*ask)
        self.assertEqual((code, starts, "Midiendo" in out), (0, [], False))
        self.assertIn("Motor elegido · polystrata", out)
        with self.launcher.open("a") as f:
            f.write("# nueva\n")
        self.assertIn("Midiendo polystrata", self.auto(*ask)[1])
        data = json.loads(self.auto(weights, "--json")[1])
        self.assertEqual(data["choice"]["engine"], "polystrata")

    def test_a_tie_or_a_slower_engine_keeps_the_reference(self):
        weights = str(tiny(self.root / "toy.gguf"))
        self.setup(pause=0.02)
        code, out, err, _ = self.auto(weights, "--bench", "--rounds", "2", pause=0.001)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Motor elegido · llama.cpp · es claramente el más rápido", out)

    def test_discards_engines_and_remembers_why(self):
        weights = str(tiny(self.root / "toy.gguf"))
        self.setup(refuse="unsupported GGUF architecture 'toy' in x")
        code, out, err, starts = self.auto(weights, "--bench")
        self.assertEqual((code, err, starts), (0, "", []))
        self.assertIn("polystrata · descartado · PolyStrata no admite la arquitectura toy", out)
        self.assertIn("Motor elegido · llama.cpp · ningún otro motor", out)
        # It would work now, but it is not tried again until asked.
        self.setup()
        self.assertNotIn("Arrancando", self.auto(weights, "--bench")[1])
        self.assertIn("Arrancando", self.auto(weights, "--bench", "--refresh", "--rounds", "2")[1])
        later = time.time() + choice.REFUSED + 1
        (note,) = (compare.store().parent / "eleccion").glob("*.json")
        self.assertTrue(choice.refusal(note))
        with patch.object(choice.time, "time", return_value=later):
            self.assertIsNone(choice.refusal(note))
        note.write_text("{}")
        self.assertIsNone(choice.refusal(note))

    def test_an_open_engine_is_not_remembered_as_a_failure(self):
        weights = str(tiny(self.root / "toy.gguf"))
        with patch.object(external, "launch", side_effect=external.Busy("ya está abierto")):
            self.assertIn("ya está abierto", self.auto(weights, "--bench")[1])
        self.assertFalse((compare.store().parent / "eleccion").exists())

    def test_another_engine_opens_what_the_reference_cannot(self):
        weights = str(tiny(self.root / "toy.gguf"))
        ask = (weights, "--ask", "hola", "--rounds", "2")
        code, out, err, starts = self.auto(*ask, problem="arquitectura desconocida")
        self.assertEqual((code, err, starts), (0, "", []))
        self.assertIn("Motor elegido · polystrata · llama.cpp no puede abrir este modelo", out)
        self.setup(refuse="unsupported GGUF architecture 'toy' in x")
        code, _, err, _ = self.auto(*ask, "--refresh", problem="arquitectura desconocida")
        self.assertEqual(code, 1)
        self.assertIn("Ningún motor instalado puede con este modelo", err)
        self.assertIn("arquitectura desconocida", self.auto(*ask, names=(), problem="arquitectura desconocida")[2])

    def test_compression_needs_permission(self):
        weights = tiny(self.root / "toy.gguf")
        name = "local:toy-q4_k_m:" + external.magnitude_hash(weights)[:12]
        self.setup(models=[name], health=dict(ok=True), base="/inference")
        args = (str(weights), "--bench", "--rounds", "2")
        code, out, err, starts = self.auto(*args, names=("magnitude",))
        self.assertEqual((code, err, starts), (0, "", []))
        self.assertIn("comprime la memoria de la conversación", out)
        self.assertNotIn("Arrancando", out)
        out = self.auto(*args, "--accept-compression", names=("magnitude",))[1]
        self.assertIn("Motor elegido · magnitude", out)
        # Strata keeps the options of its owner, which are only known once it is asked.
        with patch.object(external, "launch", return_value=contextlib.nullcontext((None, dict(kv="int8")))):
            out = self.auto(*args, names=("strata",))[1]
        self.assertIn("strata · descartado · Comprime la memoria de la conversación (int8)", out)

    def test_a_chosen_engine_runs_without_measuring(self):
        weights = str(tiny(self.root / "toy.gguf"))
        code, out, err = self.cli(weights, "--engine", "polystrata", "--ask", "hola")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("hola hola", out)
        self.assertEqual(compare.stored()[0], [])
        self.stopped()
        out = self.auto(weights, "--engine", "llama.cpp", "--ask", "hola")[1]
        self.assertIn("responde llama.cpp", out)
        self.assertNotIn("Motor elegido", out)
        for args in (("--engine", "seppia"), (weights, "--engine", "seppia", "--bench"), (weights, "--engine", "seppia")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                cli.main(list(args))

    def test_pick_never_trades_answers_for_speed(self):
        def row(name, ms, right=3):
            uses = {
                n: dict(rows=[dict(total_ms=v, decode_tps=1000 / v) for v in (ms, ms * 1.01)])
                for n in compare.USES
            }
            checks = {str(i): "correcta" if i < right else "incorrecta" for i in range(3)}
            return dict(engine=name, uses=uses, checks=checks)

        own = row("llama.cpp", 100)
        self.assertIs(choice.pick(own, [row("a", 97)]), own)
        self.assertIs(choice.pick(own, [row("a", 50, right=2)]), own)
        self.assertEqual(choice.pick(own, [row("a", 80), row("b", 60)], ("chat",), "generation")["engine"], "b")
        self.assertEqual(choice.pick(None, [row("a", 80)])["engine"], "a")
        self.assertIs(choice.pick(own, []), own)

    def test_finds_only_certain_programs(self):
        def which(name):
            return sys.executable

        with (
            patch.object(external, "known", return_value=[]),
            patch.object(external.shutil, "which", which),
            patch.dict(os.environ, {k: "" for k in ("PLANLOCK_MAYA", "PLANLOCK_STRATA")}),
        ):
            self.assertEqual(external.found(), ["seppia", "polystrata", "magnitude"])

    def test_magnitude_waits_until_it_has_looked_everywhere(self):
        def row(name):
            return dict(modelId=name, acquisitionState=dict(residencyState=dict(_tag="Ready")), contextLength=32768)

        def ready(target, complete, *names):
            data = dict(preparation=dict(discovery=dict(complete=complete)), models=[row(n) for n in names])
            settings = {}
            with patch.object(external, "ask", return_value=(0, json.dumps(data), "")):
                done = external.magnitude_ready(["x"], target, {}, settings, print)
            return done and settings["served"]

        self.assertFalse(ready("dos", False, "uno"))
        self.assertEqual(ready("dos", False, "uno", "dos"), "dos")
        with self.assertRaisesRegex(ValueError, "no tiene ese modelo"):
            ready("dos", True, "uno")
        # Without a name, the only one so far may not be the only one.
        self.assertFalse(ready("", False, "uno"))
        self.assertFalse(ready("", False, "uno", "dos"))
        self.assertEqual(ready("", True, "uno"), "uno")
        with self.assertRaisesRegex(ValueError, "varios modelos"):
            ready("", True, "uno", "dos")

    def test_failures_are_explained(self):
        weights = str(tiny(self.root / "toy.gguf"))
        cases = (
            (dict(refuse="unsupported GGUF architecture 'toy' in x"), "no admite la arquitectura toy"),
            (dict(refuse="cannot find strata-poly"), "cannot find strata-poly"),
            (dict(context=4096), "contexto de 4096"),
            (dict(fail=True), "no arrancó · sin memoria en la tarjeta"),
            (dict(log="autotune profile applied (x, +3%): --kv q4_0"), "no mantuvo la precisión"),
        )
        for values, reason in cases:
            with self.subTest(reason):
                self.setup(**values)
                code, _, err = self.cli(weights, "--measure", "polystrata")
                self.assertEqual(code, 1)
                self.assertIn(reason, err)
        self.stopped()
        self.assertEqual(compare.stored(), ([], 0))

    def test_always_stops(self):
        weights = str(tiny(self.root / "toy.gguf"))
        for error, code in ((KeyboardInterrupt, 130), (RuntimeError("fallo"), 1)):
            with patch.object(compare, "run", side_effect=error):
                self.assertEqual(self.cli(weights, "--measure", "polystrata")[0], code)
            self.stopped()

        def wait(*_):
            time.sleep(5)

        low = hardware.Memory(32000, 500, 36000)
        with patch.object(external, "memory", return_value=low), patch.object(compare, "run", wait):
            self.assertIn("agotado", self.cli(weights, "--measure", "polystrata")[2])
        self.stopped()

    def test_names_for_ollama_files(self):
        blob = self.root / "sha256-abc"
        blob.write_bytes(b"x")
        for broken in ((), ("symlink_to",)):
            with patch.object(Path, "symlink_to", side_effect=OSError) if broken else patch.dict({}):
                with external.named(blob, "qwen3.6:35b") as link:
                    self.assertEqual(link.name, "qwen3.6-35b.gguf")
                    self.assertTrue(link.samefile(blob))
                self.assertFalse(link.exists())
                self.assertEqual(blob.read_bytes(), b"x")
        with (
            patch.object(Path, "symlink_to", side_effect=OSError),
            patch.object(os, "link", side_effect=OSError),
            self.assertRaisesRegex(ValueError, "PLANLOCK_HOME"),
            external.named(blob, "x"),
        ):
            pass

    def test_windows_shell_characters(self):
        cmd = [r"C:\PolyStrata\bin\polystrata.cmd"]
        self.assertEqual(external.line(cmd, "a b", 1), [*cmd, "a b", "1"])
        for bad in ("a&b", "%PATH%", 'x"y'):
            with self.assertRaises(ValueError):
                external.line(cmd, bad)
            self.assertEqual(external.line(["polystrata"], bad)[1], bad)

    def test_precision_warning_and_arguments(self):
        row = dict(
            engine="a",
            rounds=1,
            weights=dict(sha256="1", file="x"),
            uses={k: dict(rows=[dict(total_ms=1)]) for k in compare.USES},
        )
        rows = [dict(row, settings=dict(kv="fp16")), dict(row, engine="b", settings=dict(kv="q8_0"))]
        self.assertTrue(any("en q8_0" in x for x in compare.conclude(rows)))
        self.assertFalse(any("en q8_0" in x for x in compare.conclude([rows[1], row])))
        for args in (
            ["toy", "--measure", "otro"],
            ["--measure", "basalt"],
            ["--measure", "capy"],
            ["--measure", "seppia"],
            ["--measure", "llama.cpp"],
            ["toy", "--measure", "polystrata", "--served", "uno"],
            ["toy", "--measure", "llama.cpp", "--served", "uno"],
        ):
            with self.subTest(args), self.assertRaises(SystemExit):
                self.cli(*args)


class LocateTests(unittest.TestCase):
    def test_missing_installation(self):
        with (
            patch.dict(os.environ, {"PLANLOCK_POLYSTRATA": "", "LOCALAPPDATA": "/no"}),
            patch.object(Path, "home", return_value=Path("/no")),
            patch.object(external.shutil, "which", return_value=None),
            self.assertRaisesRegex(FileNotFoundError, "PLANLOCK_POLYSTRATA"),
        ):
            external.locate("polystrata")


if __name__ == "__main__":
    unittest.main()

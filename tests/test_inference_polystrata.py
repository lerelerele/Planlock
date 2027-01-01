"""Offline checks for the PolyStrata adapter, with a stand-in launcher that starts a child server."""

import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from planlock import compare, hardware, polystrata
from tests import test_inference_compare as base
from tests.test_inference_cli import tiny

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
elif args[0] == "serve":
    (here / "seen.json").write_text(json.dumps(dict(args=args, profile=os.getenv("STRATA_PROFILE"))))
    sys.exit(subprocess.call([sys.executable, __file__, "child", *args]))
else:
    from tests.test_inference_compare import Engine
    (here / "child.pid").write_text(str(os.getpid()))
    if setup.get("fail"):
        raise RuntimeError("sin memoria en la tarjeta")
    print(setup.get("log", ""), flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Engine)
    server.setup = dict(key=os.environ["POLYSTRATA_API_KEY"], path=setup["path"] or args[2], health=True)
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


class PolyStrataTests(unittest.TestCase):
    cli = base.CompareTests.cli

    def setUp(self):
        base.CompareTests.setUp(self)
        self.launcher = self.root / "ps" / "polystrata.py"
        self.launcher.parent.mkdir()
        self.launcher.write_text(LAUNCHER.replace("ROOT", repr(str(ROOT))), encoding="utf-8")
        self.setup(models=["uno"])
        for p in (
            patch.object(polystrata, "locate", return_value=[sys.executable, str(self.launcher)]),
            patch.object(polystrata, "graphics", return_value=[]),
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
        with patch.object(polystrata, "memory", return_value=low), patch.object(compare, "run", wait):
            self.assertIn("agotado", self.cli(weights, "--measure", "polystrata")[2])
        self.stopped()

    def test_names_for_ollama_files(self):
        blob = self.root / "sha256-abc"
        blob.write_bytes(b"x")
        for broken in ((), ("symlink_to",)):
            with patch.object(Path, "symlink_to", side_effect=OSError) if broken else patch.dict({}):
                with polystrata.named(blob, "qwen3.6:35b") as link:
                    self.assertEqual(link.name, "qwen3.6-35b.gguf")
                    self.assertTrue(link.samefile(blob))
                self.assertFalse(link.exists())
                self.assertEqual(blob.read_bytes(), b"x")
        with (
            patch.object(Path, "symlink_to", side_effect=OSError),
            patch.object(os, "link", side_effect=OSError),
            self.assertRaisesRegex(ValueError, "PLANLOCK_HOME"),
            polystrata.named(blob, "x"),
        ):
            pass

    def test_windows_shell_characters(self):
        cmd = [r"C:\PolyStrata\bin\polystrata.cmd"]
        self.assertEqual(polystrata.line(cmd, "a b", 1), [*cmd, "a b", "1"])
        for bad in ("a&b", "%PATH%", 'x"y'):
            with self.assertRaises(ValueError):
                polystrata.line(cmd, bad)
            self.assertEqual(polystrata.line(["polystrata"], bad)[1], bad)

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
            ["toy", "--measure", "basalt"],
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
            patch.object(polystrata.shutil, "which", return_value=None),
            self.assertRaisesRegex(FileNotFoundError, "PLANLOCK_POLYSTRATA"),
        ):
            polystrata.locate()


if __name__ == "__main__":
    unittest.main()

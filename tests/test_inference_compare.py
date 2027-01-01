"""Offline checks for the engine comparator, against a small local HTTP server."""

import contextlib
import inspect
import io
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from planlock import cli, compare
from tests.test_inference_cli import tiny

ANSWERS = {"47 × 36": "1692", "clave del archivo": "7319", "imprime": "22"}


class Engine(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value, status=200):
        raw = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        s = self.server.setup
        if s.get("key") and self.headers.get("Authorization") != "Bearer " + s["key"]:
            return self.reply({}, 401)
        if s.get("base"):
            self.path = self.path.removeprefix(s["base"])
        if self.path == "/v1/models":
            return self.reply(dict(data=s.get("models", [dict(id="toy")])))
        if self.path == "/health" and s.get("health"):
            value = s["health"]
            return self.reply(value if isinstance(value, dict) else dict(service="strata", loaded=True))
        if self.path == "/props" and s.get("path"):
            return self.reply(dict(model_path=s["path"]))
        self.reply({}, 404)

    def do_POST(self):
        s = self.server.setup
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(body)
        if s.get("strict") and "ignore_eos" in body:
            return self.reply(dict(error="unknown field"), 400)
        text = body["messages"][0]["content"]
        right = next((v for k, v in ANSWERS.items() if k in text), None)
        self.send_response(200)
        self.end_headers()

        def event(value):
            self.wfile.write(b"data: " + json.dumps(value).encode() + b"\n\n")
            self.wfile.flush()

        event(dict(choices=[dict(delta=dict(role="assistant"))]))
        pieces = [f"RESULTADO: {right}"] if right else ["hola "] * s.get("chunks", 8)
        for piece in pieces:
            time.sleep(s.get("pause", 0.001))
            event(dict(choices=[dict(delta={s.get("field", "content"): piece})]))
        event(dict(choices=[dict(delta={}, finish_reason="stop")]))
        if not s.get("silent"):
            usage = dict(
                completion_tokens=s.get("tokens", body["max_tokens"]),
                prompt_tokens=500,
                prompt_tokens_details=dict(cached_tokens=s.get("cached", 0)),
            )
            event(dict(choices=[], usage=usage))
        self.wfile.write(b"data: [DONE]\n\n")


@contextlib.contextmanager
def engine(**setup):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    server.setup, server.seen = setup, []
    thread = threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=0.01))
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class CompareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for p in (
            patch.dict("os.environ", {"PLANLOCK_HOME": str(self.root), "PLANLOCK_API_KEY": ""}),
            patch.object(compare, "graphics", return_value=[]),
        ):
            p.start()
            self.addCleanup(p.stop)

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_measure_and_compare(self):
        weights = tiny(self.root / "toy.gguf")
        with engine(path=str(weights), pause=0.001) as (server, url):
            code, out, err = self.cli("--measure", "rapido=" + url + "/v1", "--rounds", "2")
            self.assertEqual((code, err), (0, ""))
            self.assertIn("comprobación de documento · correcta", out)
            texts = [b["messages"][0]["content"] for b in server.seen]
            self.assertEqual(len({t[:10] for t in texts[:7]}), 7)
            self.assertTrue(server.seen[1]["ignore_eos"])
            self.assertFalse(server.seen[-1]["ignore_eos"])
        with engine(path=str(weights), pause=0.02) as (_, url):
            self.assertEqual(
                self.cli(str(weights), "--measure", "lento=" + url, "--note", "KV Q8")[0], 0
            )
        with engine(pause=0.05) as (_, url):
            self.assertEqual(self.cli("--measure", "otro=" + url)[0], 0)
        code, out, _ = self.cli("--compare")
        self.assertEqual(code, 0)
        self.assertLess(out.index("rapido ·"), out.index("lento ·"))
        self.assertIn("Mismos pesos (toy.gguf) · rapido responde antes", out)
        self.assertIn("El más rápido de todos · rapido", out)
        self.assertIn("Nota tuya · KV Q8", out)
        self.assertIn("confirmados · F32", out)
        self.assertIn("archivo desconocido · precisión desconocida", out)
        data = json.loads(self.cli("--compare", "--json")[1])
        self.assertEqual([r["engine"] for r in data["results"]], ["rapido", "lento", "otro"])
        self.assertNotIn("hola", json.dumps(data))
        with patch.object(compare, "machine", return_value=dict(other=1)):
            self.assertIn("Omitidas 3", self.cli("--compare")[1])
        file = next(compare.store().glob("*.json"))
        file.write_text(file.read_text().replace('"rounds"', '"ronda"'))
        self.assertIn("Omitidas 1", self.cli("--compare")[1])

    def test_invalid_measurements_are_rejected(self):
        for setup, reason in (
            (dict(cached=400), "reutilizó"),
            (dict(chunks=2), "de golpe"),
            (dict(silent=True), "no informa de los tokens"),
            (dict(tokens=3), "demasiado corta"),
            (dict(key="secreta"), "PLANLOCK_API_KEY"),
            (dict(models=[dict(id="a"), dict(id="b")]), "--served: a, b"),
        ):
            with self.subTest(reason), engine(**setup) as (_, url):
                code, _, err = self.cli("--measure", "x=" + url)
                self.assertEqual(code, 1)
                self.assertIn(reason, err)
        self.assertFalse(compare.store().exists())
        code, _, err = self.cli("--measure", "x=http://127.0.0.1:9")
        self.assertEqual(code, 1)
        self.assertIn("Arráncalo antes", err)
        for url in ("http://example.com:80", "https://127.0.0.1:1", "http://a:b@127.0.0.1:1", "ftp:x"):
            with self.assertRaises(ValueError):
                compare.Endpoint(url)

    def test_wrong_weights(self):
        a, b = tiny(self.root / "a.gguf"), tiny(self.root / "b.gguf", blocks=4)
        with engine(path=str(b)) as (_, url):
            code, _, err = self.cli(str(a), "--measure", "x=" + url)
        self.assertEqual(code, 1)
        self.assertIn("archivo distinto", err)
        quiet = compare.weights(str(a), None, print)
        self.assertEqual(quiet["source"], "declarados")

    def test_engine_variants(self):
        listing = [
            dict(id="grande", status=dict(value="loaded")),
            dict(id="alias", alias_of="grande", status=dict(value="loaded")),
            dict(id="otro", status=dict(value="unloaded")),
        ]
        with engine(models=listing, strict=True, key="k", field="reasoning_content") as (server, url):
            with patch.dict("os.environ", {"PLANLOCK_API_KEY": "k"}):
                code, out, err = self.cli("--measure", "x=" + url, "--rounds", "1", "--json")
        self.assertEqual((code, err), (0, ""))
        row = json.loads(out)
        self.assertEqual((row["model"], row["reduced"]), ("grande", True))
        self.assertEqual(sum("ignore_eos" in b for b in server.seen), 1)
        # A reasoning stream counts as output, but its text is not an answer.
        self.assertEqual(set(row["checks"].values()), {"incorrecta"})
        self.assertEqual(set(row["said"]), set(row["checks"]))

    def test_clock_and_fair_total(self):
        def event(**v):
            return b"data: " + json.dumps(v).encode()

        lines = [event(choices=[dict(delta=dict(content="a"))]) for _ in range(5)]
        lines += [
            event(
                choices=[dict(delta={}, finish_reason="stop")],
                usage=dict(completion_tokens=41, prompt_tokens=9),
            )
        ]
        ticks = iter([1.0, 1.1, 1.2, 1.3, 1.4])
        r = compare.timed(compare.read(lines, 0.5, lambda: next(ticks)), 101)
        self.assertEqual(r["first_ms"], 500)
        self.assertAlmostEqual(r["decode_tps"], 100, places=2)
        self.assertAlmostEqual(r["total_ms"], 1500, places=1)
        with self.assertRaisesRegex(ValueError, "incompleta"):
            compare.read(lines[:5], 0.5)

    def test_latency_uses_the_fine_clock(self):
        # Before Python 3.13, the other clock moves in steps of about 15 ms on Windows.
        self.assertIs(inspect.signature(compare.read).parameters["clock"].default, time.perf_counter)
        with patch.object(time, "monotonic", side_effect=AssertionError), engine(pause=0.001) as (_, url):
            end = compare.Endpoint(url, None)
            end.choose()
            self.assertGreater(end.ask("hola", 101)["first_ms"], 0)

    def test_conclusions_need_a_clear_gap(self):
        def row(name, times, sha="s", model="m"):
            uses = {u: dict(rows=[dict(total_ms=t) for t in times]) for u in compare.USES}
            return dict(
                engine=name,
                model=model,
                rounds=len(times),
                uses=uses,
                weights=dict(sha256=sha, file="f.gguf"),
            )

        a, near, noisy, far = (
            row("a", [100, 102]),
            row("b", [103, 104]),
            row("c", [99, 130]),
            row("d", [150, 151]),
        )
        self.assertIn("empate", compare.conclude([a, near])[0])
        self.assertIn("empate", compare.conclude([a, noisy])[0])
        self.assertIn("a responde antes. d tarda un 49 % más", compare.conclude([a, far])[0])
        self.assertEqual(len(compare.conclude([a, far])), 1)
        self.assertEqual(compare.conclude([a]), [])
        self.assertIn("una sola ronda", compare.conclude([row("a", [100]), row("b", [200])])[0])
        mixed = compare.conclude([a, row("e", [150, 151], "z")])
        self.assertEqual(len(mixed), 1)
        self.assertIn("calidad puede ser distinta", mixed[0])
        self.assertIn(
            "calidad puede ser distinta", compare.conclude([row("x", [1], None), row("y", [9], None)])[0]
        )

    def test_checks(self):
        questions = compare.checks()
        self.assertEqual(questions["documento"][0].count("7319"), 1)
        x = [3, 8, 5]
        x.append(x.pop(0) * 4)
        self.assertEqual(questions["codigo"][1], str(sum(x) - len(x)))
        self.assertEqual(questions["calculo"][1], str(47 * 36))
        for text, finish, want in (
            ("RESULTADO: 1692", "stop", "correcta"),
            ("**RESULTADO:** 1692", "stop", "correcta"),
            ("RESULTADO: 5", "stop", "incorrecta"),
            ("pienso", "length", "sin terminar"),
        ):
            self.assertEqual(compare.verdict(dict(text=text, finish=finish), "1692"), want)
        for text in ("RESULTADO: 1.692", "Resultado: 1,692", "**RESULTADO:** 47 × 36 = 1692", "RESULTADO:\n1692"):
            self.assertEqual(compare.verdict(dict(text=text, finish="stop"), "1692"), "correcta", text)
        for text in ("RESULTADO: 1.592", "RESULTADO: 16.92", "El resultado es 1692"):
            self.assertEqual(compare.verdict(dict(text=text, finish="stop"), "1692"), "incorrecta", text)

    def test_arguments(self):
        for args in (
            ["--measure", "x"],
            ["--measure", "=http://127.0.0.1:1"],
            ["--served", "a"],
            ["m", "--note", "a"],
        ):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                cli.main(args)


if __name__ == "__main__":
    unittest.main()

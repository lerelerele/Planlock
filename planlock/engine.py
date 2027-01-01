"""Temporary offline llama.cpp sessions. No prompt or reply text in the profile store."""

import contextlib
import hashlib
import http.client
import json
import math
import re
import secrets
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .hardware import graphics, memory, samples, server_env
from .models import require
from .planner import BATCHES
from .workloads import message


class Watch:
    def __init__(self, process, host=None, plan=None):
        self.process, self.host = process, host
        self.mapping = host.monitored(plan.devices) if host else {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.low = {}
        self.problem = None

    def read(self):
        """Free memory of the devices in use, and whether it is time to stop."""
        m = memory()
        values = {"ram": m.free, "commit": m.commit}
        cards = samples(self.host, self.mapping, graphics()) if self.mapping else {}
        values.update({f"gpu{i}": card[3] for i, card in cards.items()})
        hot = any(g[3] < 160 or g[4] >= 85 for g in cards.values())
        return values, m.free < 768 or m.commit < 1024 or hot

    def end(self):
        self.process.terminate()

    def sample(self):
        while not self.stop.is_set():
            try:
                values, limit = self.read()
                self.low = {k: min(self.low.get(k, v), v) for k, v in values.items()}
                if limit:
                    self.problem = "Margen de memoria o temperatura agotado"
            except (OSError, ValueError, KeyError):
                self.problem = "No se pudo vigilar la memoria"
            if self.problem and not self.stop.is_set() and self.process.poll() is None:
                self.end()
                return
            self.stop.wait(1)


def placement(log, plan):
    text = log.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"offloaded (\d+)/(\d+) layers", text)
    layers = int(matches[-1][0]) if matches else 0
    require(layers == plan.layers, f"El motor indica {layers} en lugar de {plan.layers} capas en GPU")
    found = re.findall(r"n_ubatch\s*=\s*(\d+)", text)
    require(
        plan.batch == BATCHES[0] or (found and int(found[-1]) == plan.batch),
        "El motor no confirmó el tamaño de lectura",
    )
    buffers = {}
    for d, n in re.findall(r"(\S+) model buffer size\s*=\s*([\d.]+) MiB", text):
        buffers[d] = round(buffers.get(d, 0) + float(n), 2)
    if plan.layers:
        require(
            all(buffers.get(d, 0) > 0 for d in plan.devices),
            "No se confirmó el reparto en los dispositivos",
        )
    observed = dict(layers=layers, weights_mib=buffers)
    if plan.gpu_cache:
        for key, label, requested in (
            ("gpu_cache_mib", "MoE cache size", plan.gpu_cache),
            ("ram_cache_mib", "MoE host cache size", plan.ram_cache),
        ):
            found = re.findall(label + r"\s*=\s*([\d.]+) MiB", text, re.I)
            require(
                found and 0 <= requested - float(found[-1]) < 32,
                "El motor no confirmó la caché solicitada",
            )
            observed[key] = float(found[-1])
        require("experts with direct I/O" in text, "Falta la lectura directa de expertos")
        observed["direct_io"] = True
    return observed


def cache_use(text):
    """Counters the engine prints when it releases the context. None if it has not printed them."""
    lines = re.findall(r"llama_moe_cache: (.+)", text)
    if not lines:
        return None
    use = dict(hits=0, misses=0, ram_hits=0, disk_reads=0, disk_mib=0.0)
    for line in lines:
        found = re.match(r"ubatch\s+(?:<=|>) 8: hits = (\d+), misses = (\d+)", line)
        if found:
            use["hits"] += int(found[1])
            use["misses"] += int(found[2])
        found = re.search(r"host hits = (\d+), .*reads = (\d+), read = ([\d.]+) MiB", line)
        if found:
            use.update(ram_hits=int(found[1]), disk_reads=int(found[2]), disk_mib=float(found[3]))
    return use


class Session:
    def __init__(self, port, key):
        self.port = port
        self.headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}

    @contextlib.contextmanager
    def request(self, route, body=None, timeout=180):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            raw = json.dumps(body).encode() if body is not None else None
            conn.request("POST" if raw else "GET", route, raw, self.headers)
            yield conn.getresponse()
        finally:
            conn.close()

    def ready(self):
        try:
            with self.request("/health", timeout=2) as r:
                return r.status == 200 and json.load(r).get("status") == "ok"
        except (OSError, http.client.HTTPException, ValueError):
            return False

    def call(self, route, body):
        with self.request(route, body, timeout=60) as r:
            require(r.status == 200, f"El motor rechazó la petición (HTTP {r.status})")
            return json.load(r)

    def stream(self, route, body, timeout=180):
        with self.request(route, body, timeout) as r:
            if r.status != 200:
                raise Rejected(f"El motor rechazó la petición (HTTP {r.status})")
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return
                item = json.loads(payload)
                require(not item.get("error"), "El motor devolvió un error")
                yield item

    def measure(self, index, length):
        """Numeric continuation. A control for equal answers, not a sample of real use."""
        n = 2300 + index * 11
        prompt = (
            f"# sample {index:04d} in Python\n# Continue this list of consecutive integers up to {n + 80}.\n"
            "values = [" + ", ".join(str(n + i) for i in range(10)) + ","
        )
        return self.complete(prompt, length)

    def workload(self, name, index, context, tokens=None):
        text, length = message(
            name,
            index,
            context,
            lambda s: len(self.call("/tokenize", dict(content=s))["tokens"]),
            tokens,
        )
        chat = dict(messages=[dict(role="user", content=text)])
        return self.complete(self.call("/apply-template", chat)["prompt"], length, 900)

    def complete(self, prompt, length, timeout=180):
        body = dict(
            prompt=prompt,
            n_predict=length,
            temperature=0,
            seed=19019,
            stream=True,
            cache_prompt=False,
            ignore_eos=True,
        )
        tic = time.perf_counter()
        pieces, first, final = [], None, None
        for item in self.stream("/completion", body, timeout):
            if item.get("content"):
                if not pieces:
                    first = time.perf_counter()
                pieces.append(item["content"])
            if item.get("stop"):
                final = item
                break
        elapsed = time.perf_counter() - tic
        require(first and final and final.get("timings"), "Medición incompleta")
        t = final["timings"]
        require(
            t.get("predicted_n") == length
            and t["prompt_n"] > 0
            and not final.get("truncated")
            and all(math.isfinite(v) and v > 0 for v in (t["prompt_ms"], t["predicted_ms"])),
            "Recuento o tiempos de tokens inválidos",
        )
        answer = "".join(pieces)
        require(answer.strip(), "Respuesta de prueba vacía")
        return dict(
            first_ms=round((first - tic) * 1000, 3),
            wall_ms=round(elapsed * 1000, 3),
            prompt_tps=round(1000 * t["prompt_n"] / t["prompt_ms"], 3),
            decode_tps=round(1000 * length / t["predicted_ms"], 3),
            prompt_tokens=t["prompt_n"],
            output=hashlib.sha256(answer.encode()).hexdigest(),
        )

    def chat(self, messages):
        """Without a limit of its own, an answer can use the rest of the context."""
        body = dict(
            messages=messages,
            stream=True,
            stream_options=dict(include_usage=True),
            temperature=0,
            seed=19019,
            cache_prompt=True,
            reasoning_effort="low",
            chat_template_kwargs=dict(enable_thinking=False),
        )
        return speak(self.stream("/v1/chat/completions", body))


class Unanswered(ValueError):
    """One question failed, but the engine is still there for the next."""


class Rejected(Unanswered, RuntimeError):
    """The engine refused a request, for example because the conversation does not fit."""


# Tokens that the chat template adds around each message, roughly.
MARKS = 8


class Conversation:
    """The questions and answers so far. It forgets the oldest ones before they fill the context."""

    def __init__(self, session, context, log):
        self.session, self.context, self.log = session, context, log
        self.clear()

    def clear(self):
        self.messages = []
        # Tokens for each character. Corrected with what the engine counts.
        self.rate = 0.4

    def tokens(self, messages):
        return self.rate * sum(len(m["content"]) for m in messages) + MARKS * len(messages)

    def ask(self, text):
        messages = [*self.messages, dict(role="user", content=text)]
        # Leave a part of the context for the answer.
        while len(messages) > 1 and self.tokens(messages) > self.context * 0.6:
            messages = messages[2:]
        while True:
            try:
                answer, used = self.session.chat(messages)
                break
            except Rejected:
                if len(messages) == 1:
                    raise
                messages = messages[2:]
        if len(messages) <= len(self.messages):
            self.log("[He olvidado el principio de la conversación para hacer sitio. Con --context cabe más.]")
        self.messages = [*messages, dict(role="assistant", content=answer)]
        size = sum(len(m["content"]) for m in self.messages)
        if used and size > 400:
            self.rate = max(0.1, (used - MARKS * len(self.messages)) / size)


def speak(items):
    """Print an answer as it arrives, and say so when it is missing or cut. Returns it with all the tokens used."""
    thinking, finish, used, pieces = False, None, None, []
    for item in items:
        usage = item.get("usage") or {}
        used = sum(usage.get(k) or 0 for k in ("prompt_tokens", "completion_tokens")) or used
        for choice in item.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if text:
                if thinking and not pieces:
                    print()
                print(text, end="", flush=True)
                pieces.append(text)
            elif not thinking and not pieces and (delta.get("reasoning_content") or delta.get("reasoning")):
                print("(pensando…)", end="", flush=True)
                thinking = True
            finish = choice.get("finish_reason") or finish
    print()
    advice = "Repite con un --context mayor que el actual (8192 si no lo indicaste)."
    if pieces and finish == "length":
        print(f"[Respuesta cortada por falta de espacio. {advice}]")
    if pieces and finish:
        return "".join(pieces), used
    if thinking and finish == "length":
        raise Unanswered(f"El modelo gastó todo el espacio pensando y no llegó a responder. {advice}")
    if finish:
        raise Unanswered("El modelo terminó sin escribir nada. Prueba con otra pregunta.")
    raise Unanswered("El motor cortó la respuesta antes de terminar.")


@contextlib.contextmanager
def serve(exe, model, host, plan, ctx, counters=False):
    """With counters, an idle engine releases its context and reports how the cache was used."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    session = Session(port, key)
    args = [
        str(exe),
        "--offline",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "-m",
        str(model.path),
        "--alias",
        "planlock-local",
        "-c",
        str(ctx),
        "-np",
        "1",
        "-lv",
        "4",
        "-b",
        str(plan.batch),
        "-ub",
        str(plan.batch),
        "-t",
        str(min(8, host.cores)),
        "-tb",
        str(min(8, host.cores)),
        *plan.args(host.options),
    ]
    if "--cache-ram" in host.options:
        args += ["--cache-ram", "0"]
    counters = counters and bool(plan.gpu_cache) and "--sleep-idle-seconds" in host.options
    if counters:
        args += ["--sleep-idle-seconds", str(IDLE)]
    env = dict(server_env(), LLAMA_API_KEY=key)
    if plan.gpu_cache:
        env["LLAMA_MOE_CACHE_DIRECT_IO"] = "1"
    with tempfile.TemporaryDirectory(prefix="planlock-") as directory:
        log = Path(directory) / "motor.log"
        start = time.monotonic()
        with log.open("xb") as output:
            proc = subprocess.Popen(
                args,
                cwd=exe.parent,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            watch = Watch(proc, host, plan)
            try:
                watch.thread.start()
                while not session.ready():
                    if proc.poll() is not None:
                        text = log.read_text(encoding="utf-8", errors="replace")
                        reason = re.search(
                            r"key ([\w.]+) has wrong array length; expected (\d+), got (\d+)", text
                        )
                        if reason:
                            raise Incompatible(
                                f"GGUF incompatible con el motor: {reason[1]} contiene "
                                f"{reason[3]} valores y el motor requiere {reason[2]}."
                            )
                        raise load_error(text, proc.returncode)
                    if time.monotonic() - start > 360:
                        raise TimeoutError("Tiempo de carga agotado")
                    time.sleep(0.25)
                session.load_s = round(time.monotonic() - start, 3)
                session.placement = placement(log, plan)
                session.watch = watch
                session.log = log if counters else None
                yield session
            finally:
                watch.stop.set()
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                watch.thread.join(20)
                if watch.problem:
                    raise RuntimeError(watch.problem)


class Incompatible(ValueError):
    """A different memory split cannot repair a model format mismatch."""


def load_error(text, code):
    """Explain a failed load with the engine's own words. Only format problems end the search."""
    found = re.search(r"error loading model: (.+)", text)
    if not found:
        return RuntimeError(f"El motor terminó durante la carga (código {code})")
    detail = found[1].strip()[:300]
    if re.search(r"\btensor\b|\bkey\b|architecture|re-convert|hyperparameters|vocab", detail) and not (
        re.search(r"alloc|memory|buffer", detail)
    ):
        return Incompatible("El motor no admite este archivo: " + detail)
    return RuntimeError("El motor no pudo cargar el modelo: " + detail)


IDLE = 3
METRICS = ("first_ms", "wall_ms", "prompt_tps", "decode_tps")


def benchmark(session, options):
    """Two control answers, then every kind of use with the model already loaded."""
    control = [session.measure(i, 16)["output"] for i in range(2)]
    # The first long input also pays for the engine's own preparation, so it is not measured.
    for name in [n for n in options["workloads"] if n != "chat"][:1]:
        session.workload(name, options["rounds"], options["context"], options["tokens"])
    uses = {}
    for name in options["workloads"]:
        rows = [
            session.workload(name, i, options["context"], options["tokens"])
            for i in range(options["rounds"])
        ]
        uses[name] = dict(
            rows=rows, median={k: round(statistics.median(r[k] for r in rows), 3) for k in METRICS}
        )
    use = None
    limit = time.monotonic() + IDLE + 40
    while session.log and use is None and time.monotonic() < limit:
        time.sleep(0.5)
        use = cache_use(session.log.read_text(encoding="utf-8", errors="replace"))
    require(
        use is None or use["hits"] + use["misses"] > 0,
        "El motor reservó la caché de expertos, pero no la utilizó",
    )
    return dict(
        load_s=session.load_s,
        placement=session.placement,
        cache_use=use,
        control=control,
        workloads=uses,
        minimum_free_mib=dict(session.watch.low),
    )

"""Measure any local engine through the same public API and clock, then compare stored runs."""

import http.client
import json
import math
import os
import platform
import re
import secrets
import statistics
import time
from urllib.parse import urlsplit

from .hardware import graphics, memory
from .integrity import precision, published, verify
from .models import inspect, paths, require, resolve
from .tuning import digest, save
from .workloads import body, compose

# 2: the warm-up includes a long input.
VERSION = 2
CONTEXT = 8192
# Characters of input and tokens of output. Equal text for all, whatever their tokenizer.
USES = {"chat": (0, 256), "codigo": (8000, 256), "documentos": (16000, 128)}
CHECK_TOKENS = 1024
NAME = re.compile(r"[\w][\w .+-]{0,39}")
TIE = 0.05


class Endpoint:
    """A streaming chat API on this computer."""

    def __init__(self, url, key=None):
        u = urlsplit(url)
        try:
            port = u.port or 80
        except ValueError:
            port = 0
        require(
            u.scheme == "http" and port and not (u.username or u.query or u.fragment),
            "Indica la dirección como http://127.0.0.1:8080",
        )
        require(
            u.hostname in ("127.0.0.1", "localhost", "::1"),
            "Solo se comparan motores de este equipo (127.0.0.1 o localhost)",
        )
        self.host, self.port = u.hostname, port
        self.base = u.path.rstrip("/").removesuffix("/v1")
        self.headers = {"Content-Type": "application/json"}
        if key:
            self.headers["Authorization"] = "Bearer " + key
        self.model = None
        self.reduced = False

    def open(self, route, body=None, timeout=900):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            raw = json.dumps(body).encode() if body is not None else None
            conn.request("POST" if raw else "GET", self.base + route, raw, self.headers)
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise

    def get(self, route):
        conn, r = self.open(route, timeout=20)
        try:
            require(
                r.status not in (401, 403),
                "El motor pide una clave. Ponla en la variable PLANLOCK_API_KEY.",
            )
            require(r.status == 200, f"El motor no ofrece {route} (HTTP {r.status})")
            return json.loads(r.read(4 << 20))
        finally:
            conn.close()

    def choose(self, wanted=None):
        """Use the loaded model. Never guess between several."""
        try:
            rows = self.get("/v1/models")["data"]
            rows = [m for m in rows if isinstance(m["id"], str) and not m.get("alias_of")]
        except OSError as exc:
            raise RuntimeError(
                f"No hay ningún motor en {self.host}:{self.port}. Arráncalo antes."
            ) from exc
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("El motor devuelve una lista de modelos no reconocida") from exc
        if wanted:
            self.model = wanted
            return wanted
        status = [m.get("status") for m in rows]
        loaded = [
            m
            for m, s in zip(rows, status, strict=True)
            if isinstance(s, dict) and s.get("value") == "loaded"
        ]
        rows = loaded if loaded else rows
        require(rows, "El motor no tiene ningún modelo cargado")
        names = ", ".join(clean(m["id"], 60) for m in rows[:8])
        require(len(rows) == 1, f"El motor ofrece varios modelos. Elige uno con --served: {names}")
        self.model = rows[0]["id"]
        return self.model

    def weights_path(self):
        """llama.cpp and PolyStrata tell a local client which file they loaded."""
        try:
            path = self.get("/props").get("model_path")
        except (OSError, ValueError, AttributeError, http.client.HTTPException):
            return None
        return path if isinstance(path, str) and path else None

    def post(self, text, tokens, **extra):
        """Start a streamed answer. Without reasoning, if the engine lets us choose."""
        basic = dict(
            model=self.model,
            messages=[dict(role="user", content=text)],
            max_tokens=tokens,
            temperature=0,
            stream=True,
            stream_options=dict(include_usage=True),
        )
        extra = dict(
            extra, seed=19019, cache_prompt=False, chat_template_kwargs=dict(enable_thinking=False)
        )
        tic = time.perf_counter()
        conn, r = self.open("/v1/chat/completions", basic if self.reduced else dict(basic, **extra))
        if r.status in (400, 422) and not self.reduced:
            # Strict servers refuse fields outside the common API.
            conn.close()
            self.reduced = True
            tic = time.perf_counter()
            conn, r = self.open("/v1/chat/completions", basic)
        if r.status != 200:
            try:
                detail = clean(r.read(2000).decode("utf-8", "replace"), 200)
            finally:
                conn.close()
            raise RuntimeError(f"El motor rechazó la petición (HTTP {r.status}) {detail}")
        return conn, r, tic

    def ask(self, text, tokens):
        conn, r, tic = self.post(text, tokens, ignore_eos=tokens != CHECK_TOKENS)
        try:
            return read(r, tic)
        finally:
            conn.close()

    def chat(self, question):
        """Print one answer as it arrives."""
        conn, r, _ = self.post(question, 1024)
        visible = finished = False
        try:
            for item in events(r):
                for choice in item.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        print(text, end="", flush=True)
                        visible = True
                    finished = finished or bool(choice.get("finish_reason"))
        finally:
            conn.close()
        print()
        require(finished and visible, "Respuesta incompleta. Revisa la plantilla de chat y el contexto.")


def clean(text, limit):
    return "".join(c if c.isprintable() else " " for c in str(text))[:limit]


def events(lines):
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        item = json.loads(payload)
        require(isinstance(item, dict) and not item.get("error"), "El motor devolvió un error")
        yield item


# Before Python 3.13, time.monotonic moves in steps of about 15 ms on Windows.
def read(lines, tic, clock=time.perf_counter):
    """Time the visible stream. Token counts come from the engine, never from the chunks."""
    first = last = None
    chunks, answer, finish = 0, [], None
    usage, timings = {}, {}
    for item in events(lines):
        usage = item.get("usage") or usage
        timings = item.get("timings") or timings
        for choice in item.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                last = clock()
                first = first or last
                chunks += 1
                answer.append(delta.get("content") or "")
            finish = choice.get("finish_reason") or finish
    require(first and finish, "Respuesta incompleta")
    count = usage.get("completion_tokens") or timings.get("predicted_n")
    size = usage.get("prompt_tokens")
    require(
        type(count) is int and count > 0 and type(size) is int and size > 0,
        "El motor no informa de los tokens usados, así que no se puede medir su velocidad",
    )
    cached = (
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0
    )
    return dict(
        first_ms=round((first - tic) * 1000, 3),
        stream_ms=round((last - first) * 1000, 3),
        tokens=count,
        prompt_tokens=size,
        cached=cached,
        chunks=chunks,
        engine_tps=timings.get("predicted_per_second"),
        finish=finish,
        text="".join(answer),
    )


def timed(r, length):
    """Time for the same number of tokens, also when an engine ends its answer early."""
    require(r["tokens"] >= 16, "Respuesta demasiado corta para medir la velocidad")
    require(
        r["chunks"] >= 4 and r["stream_ms"] > 0,
        "El motor entrega la respuesta de golpe, así que no se puede medir su velocidad",
    )
    require(
        r["cached"] <= max(64, r["prompt_tokens"] // 10),
        "El motor reutilizó una entrada anterior. La medición no sería comparable.",
    )
    decode = 1000 * (r["tokens"] - 1) / r["stream_ms"]
    return dict(
        first_ms=r["first_ms"],
        decode_tps=round(decode, 3),
        total_ms=round(r["first_ms"] + 1000 * (length - 1) / decode, 3),
        prompt_tokens=r["prompt_tokens"],
        tokens=r["tokens"],
        engine_tps=r["engine_tps"],
    )


def healthy():
    m = memory()
    require(m.free >= 768, "Queda muy poca RAM libre. Prueba detenida.")
    require(all(g[4] < 85 for g in graphics()), "La GPU ha superado 84 °C. Prueba detenida.")


def checks():
    """Three questions with one right answer. They detect a broken setup, not a better model."""
    text = body("documentos", 7, USES["documentos"][0])
    middle = text.index("\n\n", len(text) // 2)
    text = text[:middle] + "\n\nLa clave del archivo histórico es 7319." + text[middle:]
    end = " Termina con una línea que contenga solo RESULTADO: y el número."
    return {
        "calculo": ("¿Cuánto es 47 × 36?" + end, "1692"),
        "documento": (f"Documento:\n\n{text}\n\n¿Cuál es la clave del archivo histórico?" + end, "7319"),
        "codigo": (
            "¿Qué imprime este programa?\n```python\nx = [3, 8, 5]\nx.append(x.pop(0) * 4)\n"
            "print(sum(x) - len(x))\n```" + end,
            "22",
        ),
    }


def verdict(r, expected):
    """Read the last number of the result line, which may separate its thousands."""
    lines = re.findall(r"\bresultado\b[^\w\n]*[:=][^\w\n]*\n?([^\n]*\d[^\n]*)", r["text"], re.I)
    found = re.findall(r"-?\d{1,3}(?:[.,\s]\d{3})+(?!\d)|-?\d+(?:[.,]\d+)?", lines[-1]) if lines else []
    if found:
        number = re.sub(r"(?<=\d)[.,\s](?=\d{3}(?!\d))", "", found[-1])
        return "correcta" if re.sub(r"[.,]0+$", "", number) == expected else "incorrecta"
    return "sin terminar" if r["finish"] == "length" else "incorrecta"


def run(end, rounds, log):
    """Two discarded requests, short and long, then every use and the checks. Each input starts differently."""
    healthy()
    log("Calentando el motor…")
    end.ask(f"[{secrets.token_hex(4)}] " + compose("chat", 9, ""), 32)
    long = compose("documentos", 9, body("documentos", 9, USES["documentos"][0]))
    end.ask(f"[{secrets.token_hex(4)}] " + long, 8)
    uses = {}
    for name, (size, length) in USES.items():
        rows = []
        for i in range(rounds):
            healthy()
            text = f"[{secrets.token_hex(4)}] " + compose(name, i, body(name, i, size))
            rows.append(timed(end.ask(text, length), length))
        median = {
            k: round(statistics.median(r[k] for r in rows), 3)
            for k in ("first_ms", "decode_tps", "total_ms")
        }
        uses[name] = dict(rows=rows, median=median)
        log(f"  {name} · {median['decode_tps']:.1f} tok/s · primer token {median['first_ms']:.0f} ms")
    answers, said = {}, {}
    for name, (question, expected) in checks().items():
        healthy()
        r = end.ask(question, CHECK_TOKENS)
        answers[name] = verdict(r, expected)
        if answers[name] != "correcta":
            said[name] = clean(" ".join(r["text"].split())[-160:], 160)
        log(f"  comprobación de {name} · {answers[name]}")
        if name in said:
            log(f"    esperaba {expected} · respondió «…{said[name]}»")
    return dict(uses=uses, checks=answers, said=said, reduced=end.reduced)


def machine():
    return dict(
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        cores=os.cpu_count(),
        ram=memory().total,
        gpus=[g[:3] for g in graphics()],
    )


def weights(name, reported, log):
    """The file behind a server: confirmed when the engine names it, otherwise only declared."""
    unknown = dict(sha256=None, precision=None, file=None, source="desconocidos")
    if not name:
        if not reported:
            return unknown
        unknown["file"] = clean(re.split(r"[\\/]", reported)[-1], 120)
        try:
            path = resolve(reported)
            model = inspect(path)
        except (OSError, ValueError, LookupError, KeyError, UnicodeDecodeError):
            return unknown
    else:
        path = resolve(name)
        model = inspect(path)
        if reported:
            try:
                same = os.path.samefile(path, reported)
            except OSError:
                same = None
            require(same is not False, "El motor ha cargado un archivo distinto del modelo indicado")
            reported = reported if same else None
    return dict(
        sha256=verify(model, log)["sha256"],
        precision=precision(model),
        file=label(path, name),
        source="confirmados" if reported else "declarados",
    )


def foreign(path, reported):
    """A converted format. Its weights cannot be matched with those of a GGUF."""
    if reported:
        require(os.path.samefile(path, reported), "El motor ha cargado un archivo distinto del modelo indicado")
    return dict(sha256=None, precision=None, file=clean(path.name, 120), source="formato propio")


def label(path, name=None):
    """Ollama stores each model under its digest, which says nothing to a reader."""
    return (
        path.name[:19] + "…"
        if published(path) and not name
        else clean(re.split(r"[\\/]", name or path.name)[-1], 120)
    )


def store():
    return paths()[0] / "comparador"


def keep(name, model, origin, rounds, note, result, settings=None, identity=None):
    row = dict(
        version=VERSION,
        engine=name,
        model=clean(re.split(r"[\\/]", model)[-1] if model.endswith(".gguf") else model, 120),
        weights=origin,
        rounds=rounds,
        note=clean(note, 120) if note else None,
        settings=settings,
        identity=identity,
        machine=digest(machine()),
        measured_at=int(time.time()),
        **result,
    )
    save(store() / (digest([name.lower(), row["model"]]) + ".json"), row)
    return row


def stored():
    """Runs of this machine and protocol. Others are counted, never mixed."""
    here, rows, other = digest(machine()), [], 0
    for file in sorted(store().glob("*.json")):
        row = recorded_row(file)
        if row is None or row["machine"] != here:
            other += 1
        else:
            rows.append(row)
    return sorted(rows, key=score), other


def recorded_row(file):
    try:
        if file.stat().st_size > 4 << 20:
            return None
        doc = json.loads(file.read_bytes())
        row = doc["content"]
        good = (
            doc["checksum"] == digest(row)
            and row["version"] == VERSION
            and set(row["uses"]) == set(USES)
            and isinstance(row.get("settings") or {}, dict)
            and all(0 < v < math.inf for v in scores(row))
        )
        return row if good else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def scores(row, names=None, metric="balanced"):
    """Geometric mean of the uses, one value for each round. Lower is better."""

    def cost(r):
        return r["total_ms"] if metric == "balanced" else 1000 / r["decode_tps"]

    columns = [[cost(r) for r in row["uses"][n]["rows"]] for n in names or row["uses"]]
    return [math.exp(statistics.fmean(map(math.log, c))) for c in zip(*columns, strict=True)]


def score(row, names=None, metric="balanced"):
    return statistics.median(scores(row, names, metric))


def beats(a, b, names=None, metric="balanced"):
    """A clear advantage: over 5 % and with every round faster than any round of the other."""
    first, second = scores(a, names, metric), scores(b, names, metric)
    return (
        min(len(first), len(second)) > 1
        and statistics.median(second) > statistics.median(first) * (1 + TIE)
        and max(first) < min(second)
    )


# 16-bit formats of the conversation memory. None of them compresses it.
WHOLE = ("fp16", "bf16")


def kv(row):
    """Precision of the conversation memory, when Planlock started the engine and knows it."""
    return (row.get("settings") or {}).get("kv")


def conclude(rows):
    """Only equal weights support a claim about the engine itself."""
    groups = {}
    for row in rows:
        if row["weights"]["sha256"]:
            groups.setdefault(row["weights"]["sha256"], []).append(row)
    lines = []
    for group in groups.values():
        if len(group) < 2:
            continue
        first, second = group[:2]
        title = f"Mismos pesos ({first['weights']['file']})"
        gain = 100 * (score(second) / score(first) - 1)
        if beats(first, second):
            lines.append(
                f"{title} · {first['engine']} responde antes. {second['engine']} tarda un {gain:.0f} % más."
            )
        elif min(first["rounds"], second["rounds"]) < 2:
            lines.append(f"{title} · una sola ronda no basta para elegir. Mide con --rounds 3.")
        else:
            lines.append(f"{title} · empate entre {first['engine']} y {second['engine']}.")
        if kv(first) and kv(second) and kv(first) != kv(second) and {kv(first), kv(second)} - set(WHOLE):
            lines.append(
                f"Ojo · {first['engine']} guarda la conversación en {kv(first)} y {second['engine']} en "
                f"{kv(second)}. No es una comparación con la misma precisión."
            )
    known = {row["weights"]["sha256"] for row in rows}
    if len(rows) > 1 and (len(known) > 1 or None in known):
        clear = all(beats(rows[0], r) for r in rows[1:])
        text = "El más rápido de todos" if clear else "El primero de la lista, sin ventaja clara"
        lines.append(
            f"{text} · {rows[0]['engine']} con {rows[0]['model']}. Los pesos no son los mismos o no se "
            "conocen, así que la calidad puede ser distinta."
        )
    return lines


def show(rows, other, as_json=False):
    if as_json:
        print(
            json.dumps(
                dict(results=rows, conclusions=conclude(rows) if rows else [], skipped=other),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return
    if not rows:
        print("No hay mediciones de este equipo. Empieza con --measure.")
    for row in rows:
        w = row["weights"]
        print(
            f"\n{row['engine']} · {row['model']} · {time.strftime('%Y-%m-%d %H:%M', time.localtime(row['measured_at']))}"
        )
        kinds = " · ".join(f"{k} {v:g} %" for k, v in list((w["precision"] or {}).items())[:3])
        detail = f"{w['source']} · {kinds}" if kinds else "precisión desconocida"
        print(f"  Pesos · {w['file'] or 'archivo desconocido'} · {detail}")
        s = row.get("settings")
        if s:
            size = f" · contexto {s['context']}" if s.get("context") else ""
            extra = " · lector de imágenes cargado" * bool(s.get("images"))
            extra += " · con su ajuste automático" * bool(s.get("tuned"))
            print(f"  Memoria de la conversación · {kv(row) or 'la que usa por defecto'}{size}{extra}")
        if row["note"]:
            print(f"  Nota tuya · {row['note']}")
        print(f"  {'Uso':<12} {'Entrada':>8} {'1er token':>11} {'Generación':>12} {'Total':>10}")
        for name, use in row["uses"].items():
            m = use["median"]
            size = max(r["prompt_tokens"] for r in use["rows"])
            print(
                f"  {name:<12} {size:>8} {m['first_ms']:>9.0f}ms {m['decode_tps']:>7.1f} t/s {m['total_ms']:>8.0f}ms"
            )
        right = sum(v == "correcta" for v in row["checks"].values())
        rest = ", ".join(f"{k} {v}" for k, v in row["checks"].items() if v != "correcta")
        print(
            f"  Comprobaciones · {right} de {len(row['checks'])} correctas"
            + (f" · {rest}" if rest else "")
        )
        if row["reduced"]:
            print("  El motor no aceptó todas las opciones. Puede haber razonado o terminado antes.")
        pairs = [(r["decode_tps"], r["engine_tps"]) for use in row["uses"].values() for r in use["rows"]]
        if any(isinstance(b, (int, float)) and b > 0 and abs(a / b - 1) > 0.2 for a, b in pairs):
            print(
                "  Aviso · su propio contador de velocidad difiere más de un 20 % del reloj de Planlock."
            )
    if rows:
        print()
        for line in conclude(rows):
            print(line)
        print("Total · tiempo para la misma cantidad de tokens, con el modelo ya cargado.")
        unseen = ", ".join(r["engine"] for r in rows if not kv(r))
        if unseen:
            print(f"Precisión de la memoria de la conversación sin comprobar en {unseen}.")
        print("Las comprobaciones detectan fallos graves. No miden la calidad del modelo.")
    if other:
        print(f"Omitidas {other} mediciones de otro equipo, controlador o versión.")

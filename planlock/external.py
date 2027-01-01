"""Start and stop installed engines through their public commands. Planlock never edits their settings.

Most of them open a file directly. Strata and Magnitude only serve models that they already know.
"""

import contextlib
import hashlib
import http.client
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from .compare import CONTEXT, WHOLE, Endpoint, clean
from .engine import Watch
from .hardware import graphics, memory
from .models import MIB, inspect, paths, require

LOAD_S = 1200
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NAMES = {
    "polystrata": "PolyStrata",
    "strata": "Strata",
    "basalt": "Basalt",
    "adamant": "Adamant",
    "seppia": "Seppia",
    "maya": "Maya",
    "magnitude": "Magnitude",
    "capy": "Capy",
    "ninfer": "NInfer",
}
# Engines with a format of their own. They do not open GGUF.
FORMATS = {
    "basalt": (".basalt", b"BASALTMF"),
    "adamant": (".basalt", b"BASALTMF"),
    "capy": (".ninfer", b"NINFER\0\3"),
    "ninfer": (".ninfer", b"NINFER\0\3"),
}
# Engines that run models found or added beforehand, with the options that their owner chose.
ADDED = ("strata", "magnitude")
LINUX = ("capy", "ninfer")
# Engines for GGUF files that Planlock may start by itself.
OPEN = ("seppia", "polystrata", "strata", "maya", "magnitude")
# Magnitude stores keys in 8 bits and values in 4, and its service has no option to change it.
COMPRESSED = {"magnitude": "k8v4"}
# Published Capy files, the launcher of each one and its options for one card. None needs two.
CAPY = (
    ("27b_gsq", "serve-27b-16gb.sh", []),
    ("27b", "serve-tp2.sh", None),
    ("flash_next", "serve-flash-next.sh", []),
    (
        "qwen4_35b",
        "serve-qwen4-35b.sh",
        ["--tp", "1", "--prefill-chunk", "1024", "--expert-host-layers", "16"],
    ),
    ("nemochonk", "serve-nemochonk-nano.sh", []),
    ("muse_glimmer", "serve-muse-glimmer.sh", None),
    ("inkling2", "capy-serve-inkling2-mini.sh", None),
)

MAYA = {
    "qwen4moe": r"qwen4[-_.]?(moe|35b)",
    "glm53": r"glm[-_.]?5[-_.]?3",
    "nemochonk": r"nemochonk",
    "hy4": r"\bhy[-_.]?4",
    "ik2": r"\bik2|inkling[-_.]?2",
    "ds4": r"\bds4|deepseek[-_.]?v?4",
}


class Busy(RuntimeError):
    """The engine is already open. Nothing is wrong with the model."""


def known(engine):
    """Where each installer leaves its command. Basalt, Adamant and NInfer have no fixed place."""
    home, windows = Path.home(), os.name == "nt"
    local = Path(os.getenv("LOCALAPPDATA") or home / "AppData" / "Local")
    if engine == "seppia":
        base = os.getenv("SEPPIA_INSTALL_DIR") or (local / "seppia" if windows else home / ".local")
        return [Path(base) / "bin" / ("seppia.exe" if windows else "seppia")]
    if engine == "magnitude":
        if windows:
            return [local / "Programs" / "Magnitude CLI" / "magnitude.exe"]
        return [home / ".magnitude" / "bin" / "magnitude"]
    if engine == "capy":
        return [home / "capy-flash" / "current" / "bin" / "ninfer-serve"]
    if engine in ("basalt", "adamant", "ninfer"):
        return []
    if not windows:
        return [home / ".local" / "bin" / engine]
    if engine == "maya":
        return []
    if engine == "strata":
        base = Path(os.getenv("STRATA_DATA_DIR") or local / "Strata") / "terminal"
    else:
        base = Path(os.getenv("POLYSTRATA_INSTALL_DIR") or local / "PolyStrata")
    return [base / "current" / "bin" / f"{engine}.cmd", base / "bin" / f"{engine}.cmd"]


def inside(engine, folder):
    """The command inside a folder that the user names: a source checkout or an extracted archive."""
    windows = os.name == "nt"
    if engine == "polystrata":
        venv = folder / "terminal" / ".venv" / ("Scripts/python.exe" if windows else "bin/python")
        return [str(venv), str(folder / "terminal" / "polystrata.py")]
    places = {
        "strata": ["terminal/bin/strata"],
        "basalt": ["bin/basalt"],
        "adamant": ["bin/basalt"],
        "seppia": ["bin/seppia", "seppia"],
        "maya": ["START-MAYA" if windows else "maya.sh"],
        "magnitude": ["magnitude", "bin/magnitude"],
        "capy": ["bin/ninfer-serve", "current/bin/ninfer-serve"],
        "ninfer": ["bin/ninfer-serve", "apps/ninfer-serve", "build/rtx5090-release/apps/ninfer-serve"],
    }[engine]
    end = {"strata": ".cmd", "maya": ".bat"}.get(engine, ".exe") if windows else ""
    options = [str(folder / (p + end)) for p in places]
    return [next((p for p in options if Path(p).is_file()), options[0])]


def locate(engine):
    title, variable = NAMES[engine], "PLANLOCK_" + engine.upper()
    require(os.name != "nt" or engine not in LINUX, f"{title} solo funciona en Linux")
    custom = os.getenv(variable)
    if custom:
        p = Path(custom).expanduser().absolute()
        command = inside(engine, p) if p.is_dir() else [str(p)]
        require(all(Path(x).is_file() for x in command), f"{variable} no apunta a {title} instalado")
        return command
    found = next((str(p) for p in known(engine) if p.is_file()), None)
    found = found or shutil.which("ninfer-serve" if engine == "ninfer" else engine)
    if not found:
        raise FileNotFoundError(f"No encuentro {title}. Instálalo o indica su carpeta en {variable}.")
    return [found]


def found():
    """Installed engines that open GGUF. Other programs are also called maya or strata, so the PATH is not enough."""
    names = []
    for engine in OPEN:
        sure = os.getenv("PLANLOCK_" + engine.upper()) or any(p.is_file() for p in known(engine))
        if sure or engine in ("seppia", "polystrata", "magnitude"):
            with contextlib.suppress(OSError, ValueError):
                locate(engine)
                names.append(engine)
    return names


def line(command, *args):
    """Windows passes a .cmd through its shell, where these characters would change the command."""
    full = [*command, *map(str, args)]
    if command[0].lower().endswith((".cmd", ".bat")):
        require(
            not any(re.search(r'[%&^!<>|"]', a) for a in full),
            "Ese motor no admite rutas con los caracteres % & ^ ! < > |",
        )
    return full


def ask(command, *args, env=None):
    done = subprocess.run(
        line(command, *args),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        env=env,
        creationflags=HIDDEN,
    )
    return done.returncode, done.stdout, done.stderr


def document(out, title):
    try:
        value = json.loads(out[out.index("{") :])
        require(isinstance(value, dict), "")
        return value
    except ValueError as exc:
        raise ValueError(f"Versión de {title} no reconocida. Actualízala.") from exc


def strata_models(command):
    """Models whose files are all present, with the settings file of each one."""
    code, out, _ = ask(command, "models", "list", "--installed", "--output", "json")
    rows = document(out, "Strata").get("models") or [] if code == 0 else []
    return {r["id"]: r for r in rows if r.get("component_status") == "present"}


def installed(engine, command):
    """Names of the models that the engine can run now."""
    if engine == "strata":
        return list(strata_models(command))
    _, out, _ = ask(command, "--list-models")
    rows = re.findall(r"^[* ] (\S+)\s+(.*)$", out, re.M)
    # A bracket at the end explains why a model cannot run.
    return [name for name, rest in rows if not rest.rstrip().endswith("]") and "direct GGUF" not in rest]


def choose(engine, wanted):
    if engine == "magnitude":
        # Its list only exists while it runs.
        return wanted or ""
    title, names = NAMES[engine], installed(engine, locate(engine))
    require(names, f"{title} no tiene modelos instalados.")
    shown = ", ".join(clean(n, 60) for n in names[:8])
    if wanted:
        found = [n for n in names if n.lower() == wanted.lower()]
        require(found, f"{title} no tiene ese modelo. Instalados: {shown}")
        return found[0]
    require(len(names) == 1, f"{title} tiene varios modelos. Elige uno con --served: {shown}")
    return names[0]


def weights_of(args):
    """Strata's first engine calls the GGUF --native. The others call it --model."""
    return option(args, "--native") or option(args, "--model")


def strata_model(path):
    """The model already added to Strata that uses this very file."""
    for name, row in strata_models(locate("strata")).items():
        try:
            args = json.loads(Path(row["source_config"]).read_text(encoding="utf-8-sig"))["args"]
            if os.path.samefile(weights_of([str(a) for a in args]), path):
                return name
        except (OSError, ValueError, KeyError, TypeError):
            continue
    raise LookupError(
        "Strata no tiene añadido este archivo. Hazlo una vez con strata launch --model-path ARCHIVO, "
        "ciérralo y repite la medición."
    )


def pack(engine, name):
    """A file in the engine's own format."""
    (suffix, magic), title = FORMATS[engine], NAMES[engine]
    require(
        name.lower().endswith(suffix), f"{title} solo abre archivos {suffix}, no GGUF ni modelos de Ollama"
    )
    path = Path(name).expanduser()
    require(path.is_file(), f"No existe el archivo {name}")
    with path.open("rb") as f:
        require(f.read(8) == magic, f"El archivo no tiene el formato de {title}")
    return path.resolve()


def option(args, flag):
    """Last value of an engine option, as the engine itself reads it."""
    value = None
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(flag + "="):
            value = a.split("=", 1)[1]
    return value


def wide(size, title):
    require(
        size is None or str(size).isdecimal() and int(size) >= CONTEXT,
        f"{title} usaría un contexto de {size} tokens y la comparación necesita {CONTEXT}",
    )
    return int(size) if size else None


def polystrata(command, target, network, context, env, folder):
    """Ask PolyStrata what it would run, before loading anything."""
    args = ["serve", target, *network]
    if context:
        args += ["--context", context, "--kv", "fp16"]
        env["STRATA_PROFILE"] = "lossless"
    code, out, err = ask(command, *args, "--dry-run", "--json", env=env)
    if code:
        arch = re.search(r"unsupported GGUF architecture '([^']+)'", err)
        require(
            not arch,
            f"PolyStrata no admite la arquitectura {clean(arch[1], 40) if arch else ''} de este modelo. "
            "Admite Qwen3.6, Qwen4 y Gemma 4, entre otras.",
        )
        raise ValueError("PolyStrata no puede abrirlo · " + tail(err, 1))
    cfg = document(out, "PolyStrata").get("config") or {}
    flags = [str(a) for a in cfg.get("args") or []]
    size = wide(option(flags, "--max-context"), "PolyStrata")
    return [*command, *args], dict(kv=option(flags, "--kv"), context=size, images=bool(cfg.get("vision")))


def strata(command, target, network, context, env, folder):
    """Strata serves the settings file of a model. They stay as its owner chose them."""
    row = strata_models(command).get(target) or {}
    require(row.get("source_config"), "Strata ya no tiene ese modelo")
    args = ["serve", "--config", row["source_config"], *network]
    code, out, err = ask(command, *args, "--plan", "--output", "json", env=env)
    found = re.search(r'"message": "((?:[^"\\]|\\.)*)"', out) if code else None
    require(not code, "Strata no puede abrirlo · " + (clean(found[1], 400) if found else tail(err, 1)))
    flags = [str(a) for a in (document(out, "Strata").get("plan") or {}).get("engine_argv") or []]
    context = wide(row.get("context_tokens"), "Strata")
    # Its server may answer with a placeholder path. The launch command names the real file.
    return [*command, *args], dict(kv=option(flags, "--kv"), context=context, file=weights_of(flags))


def private(folder, key):
    """A key in a file that only this user can read stays out of the process list."""
    secret = folder / "clave"
    secret.touch(mode=0o600)
    secret.write_text(key)
    return secret


def basalt(command, target, network, context, env, folder):
    args = ["serve", "--model", target, *network, "--max-context", context, "--kv", "fp16"]
    secret = private(folder, env["STRATA_API_KEY"])
    return [*command, *args, "--api-key-file", secret], dict(kv="fp16", context=context)


def adamant(command, target, network, context, env, folder):
    """An older Basalt, which only takes the key as an option."""
    args = ["serve", "--model", target, *network, "--max-context", context, "--kv", "fp16"]
    return [*command, *args, "--api-key", env["STRATA_API_KEY"]], dict(kv="fp16", context=context)


def seppia(command, target, network, context, env, folder):
    """By default it compresses weights and memory to fit the card. Keep the precision of the file."""
    args = ["serve", target, *network, "--ctx", context, "--quant", "dense=native,kv=bf16"]
    secret = private(folder, env["STRATA_API_KEY"])
    return [*command, *args, "--api-key-file", secret], dict(kv="bf16", context=context)


def maya(command, target, network, context, env, folder):
    """It needs the family of the model, taken from the file name and its architecture."""
    text = f"{target.name} {inspect(target).arch}".lower()
    family = next((name for name, pattern in MAYA.items() if re.search(pattern, text)), None)
    require(family, "Maya no admite este modelo. Admite Qwen4 MoE, GLM 5.3 y NemoChonk, entre otros")
    args = ["serve", "--model", family, "--model-path", target, *network]
    args += ["--max-context", context, "--kv", "f16"]
    run = [*command, *args, "--api-key", env["STRATA_API_KEY"]]
    return run, dict(kv="fp16", context=context)


def capy(command, target, network, context, env, folder):
    """Its own launchers hold the tested options of each published model."""
    name = re.sub(r"[-.]", "_", target.name.lower())
    found = next((row for row in CAPY if row[0] in name), None)
    require(found, "Planlock no reconoce este modelo de Capy. Conserva el nombre con el que se publicó")
    launcher = Path(command[0]).parent.parent / found[1]
    require(launcher.is_file(), f"A esta versión de Capy le falta {found[1]}")
    cards = [str(i) for i, g in enumerate(graphics()) if re.search(r"RTX (PRO|50\d\d)", g[0])][:2]
    require(cards, "Capy necesita una tarjeta RTX de la serie 50")
    alone = len(cards) == 1 or found[1] == "serve-27b-16gb.sh"
    require(not alone or found[2] is not None, "Este modelo de Capy necesita dos tarjetas RTX de la serie 50")
    # Card numbers come from nvidia-smi, which does not use the default order of CUDA.
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        NINFER_DEVICE=cards[0],
        NINFER_DEVICES=cards[0] if alone else ",".join(cards),
        NINFER_MAX_CONTEXT=str(context),
    )
    args = [target, *network, "--max-context", context, "--kv-dtype", "bf16"]
    if alone:
        args += found[2]
    secret = private(folder, env["STRATA_API_KEY"])
    return [launcher, *args, "--api-key-file", secret], dict(kv="bf16", context=context)


def ninfer(command, target, network, context, env, folder):
    """It has no keys. It listens only on this computer."""
    args = ["--artifact", target, *network, "--max-context", context, "--kv-quant", "bf16"]
    return [*command, *args], dict(kv="bf16", context=context)


def magnitude(command, target, network, context, env, folder):
    """One service for all its models. It takes the port from the environment."""
    env["MAGNITUDE_PORT"] = str(network[-1])
    return [*command, "serve"], dict(kv=COMPRESSED["magnitude"], context=None)


PREPARE = dict(
    polystrata=polystrata,
    strata=strata,
    basalt=basalt,
    adamant=adamant,
    seppia=seppia,
    maya=maya,
    magnitude=magnitude,
    capy=capy,
    ninfer=ninfer,
)


def walk(value):
    """Every pair of key and plain value inside a JSON document."""
    for key, item in value.items() if isinstance(value, dict) else enumerate(value):
        if isinstance(item, (dict, list)):
            yield from walk(item)
        else:
            yield key, item


def same(value, path):
    try:
        return isinstance(value, str) and os.path.isabs(value) and os.path.samefile(value, path)
    except (OSError, ValueError):
        return False


def magnitude_hash(path):
    """Magnitude names a file after its header, its length and both ends of its weights."""
    head, size = inspect(path).head, path.stat().st_size
    first = head + min(size - head, MIB)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while f.tell() < first:
            digest.update(f.read(min(MIB, first - f.tell())))
        f.seek(max(size - MIB, first))
        digest.update(f.read())
    digest.update(size.to_bytes(8, "little"))
    return hashlib.sha256(digest.hexdigest().encode() + b"\n").hexdigest()


def magnitude_model(rows, target, searching=False):
    """The row of a file, of a name, or the only one. None while it may still appear."""
    if isinstance(target, Path):
        digest = magnitude_hash(target)
        for row in rows:
            for _, value in walk(row):
                found = re.fullmatch(r"local:[^:]+:([0-9a-f]{12,64})", value) if isinstance(value, str) else None
                if found and digest.startswith(found[1]):
                    return row
        return None
    names = ", ".join(clean(r["modelId"], 60) for r in rows[:8])
    if target:
        found = next((r for r in rows if r["modelId"].lower() == target.lower()), None)
        require(found or searching or not rows, f"Magnitude no tiene ese modelo. Instalados: {names}")
        return found
    if searching:
        # Another model may appear, and then there would be a choice to make.
        return None
    require(len(rows) < 2, f"Magnitude tiene varios modelos. Elige uno con --served: {names}")
    return rows[0] if rows else None


def magnitude_load(command, name, env):
    """Ask for a model. Returns why it must wait, or None when Magnitude accepts."""
    try:
        code, _, err = ask(command, "models", "load", name, "--json", env=env)
    except subprocess.TimeoutExpired:
        return "Magnitude tarda en responder"
    if not code:
        return None
    try:
        error = json.loads(err[err.index("{") :])["error"]
        reason, kind = str(error["message"]), error.get("code")
    except (ValueError, KeyError, TypeError, AttributeError):
        reason, kind = " ".join(err.split()), None
    if kind in ("model_not_ready", "model_busy") or "still being assessed" in reason:
        return "Magnitude aún está evaluando los modelos de este equipo"
    raise ValueError(f"Magnitude no pudo cargarlo · {clean(reason, 500)}")


def magnitude_ready(command, target, env, settings, log):
    """Find the model, ask for it once and wait until it is in memory."""
    code, out, err = ask(command, "models", "list", "--json", env=env)
    if code:
        return False
    data = document(out, "Magnitude")
    require("preparation" in data, "Versión de Magnitude no reconocida. Actualízala.")
    state = [(r, (r.get("acquisitionState") or {}).get("residencyState")) for r in data.get("models") or []]
    searching = not ((data.get("preparation") or {}).get("discovery") or {}).get("complete")
    row = magnitude_model([r for r, residency in state if residency], target, searching)
    if not row:
        if isinstance(target, Path):
            refused = next((r for r in data.get("unsupported") or [] if same(r.get("path"), target)), None)
            if refused:
                why = "; ".join(" ".join(str(v) for _, v in walk(x)) for x in refused.get("reasons") or [])
                raise ValueError(f"Magnitude no admite este modelo · {clean(why or refused.get('detail'), 300)}")
            require(
                searching,
                "Magnitude no ha encontrado este archivo. Mira sus modelos con magnitude models list y, si está, "
                "mídelo con --measure magnitude --served y su identificador",
            )
        require(searching, "Magnitude no tiene modelos instalados.")
        return False
    residency = row["acquisitionState"]["residencyState"]
    if residency.get("_tag") == "Failed":
        reason = next((v for k, v in walk(residency) if k in ("message", "detail") and v), "sin detalle")
        raise RuntimeError("Magnitude no pudo cargarlo · " + clean(str(reason), 400))
    if residency.get("_tag") != "Ready":
        if not settings.get("served"):
            wait = magnitude_load(command, row["modelId"], env)
            if not wait:
                settings["served"] = row["modelId"]
            elif wait != settings.get("wait"):
                settings["wait"] = wait
                log(f"{wait}. Esperando, puede tardar…")
        return False
    size = next((v for k, v in walk(row) if k == "contextLength"), None)
    settings.pop("wait", None)
    settings.update(served=row["modelId"], context=wide(size, "Magnitude"))
    settings["file"] = str(target) if isinstance(target, Path) else None
    return True


@contextlib.contextmanager
def named(path, name):
    """Some engines want a .gguf name, which Ollama files lack. Lend one without copying.

    The name of an installed model passes through.
    """
    if isinstance(path, str) or path.suffix.lower() == ".gguf":
        yield path
        return
    folder = paths()[0] / "enlaces"
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / (re.sub(r"[^\w.-]+", "-", name) + ".gguf")
    link.unlink(missing_ok=True)
    try:
        link.symlink_to(path)
    except (OSError, NotImplementedError):
        try:
            os.link(path, link)
        except OSError as exc:
            raise ValueError(
                "No se pudo preparar el archivo para ese motor. Pon PLANLOCK_HOME en el disco del modelo."
            ) from exc
    try:
        yield link
    finally:
        with contextlib.suppress(OSError):
            link.unlink()


@contextlib.contextmanager
def launch(engine, path, name, log, context):
    """Serve a GGUF file with any engine that opens them."""
    target = path
    if engine == "strata":
        target, context = strata_model(path), None
    elif engine == "magnitude":
        context = None
    with (
        contextlib.nullcontext(target) if engine in ADDED else named(target, name) as file,
        serve(engine, file, log, context) as (end, settings),
    ):
        end.choose(settings.get("served"))
        yield end, settings


def halt(proc):
    """End the launcher, its server and its engine. Only the processes started here."""
    if os.name == "nt":
        if proc.poll() is None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=60,
                creationflags=HIDDEN,
            )
    else:
        # The process leads its own group, so the group id stays ours until the last member ends.
        for sign, wait in ((signal.SIGTERM, 45), (signal.SIGKILL, 10)):
            limit = time.monotonic() + wait
            try:
                os.killpg(proc.pid, sign)
                while time.monotonic() < limit:
                    proc.poll()
                    os.killpg(proc.pid, 0)
                    time.sleep(0.1)
            except ProcessLookupError:
                break
    try:
        proc.wait(20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Guard(Watch):
    """These engines manage their own VRAM. Watch what can hang or overheat the computer."""

    def __init__(self, process):
        super().__init__(process)

    def read(self):
        m, cards = memory(), graphics()
        values = {"ram": m.free, "commit": m.commit}
        values.update({f"gpu{i}": g[3] for i, g in enumerate(cards)})
        return values, m.free < 768 or m.commit < 1024 or any(g[4] >= 85 for g in cards)

    def end(self):
        halt(self.process)


def loaded(engine, end, command, target, env, settings, log):
    try:
        state = end.get("/health")
        if engine in LINUX:
            return state.get("status") == "ok"
        if engine == "seppia":
            return state.get("ready") is True
        if engine != "magnitude":
            return state.get("service") in NAMES and bool(state.get("loaded"))
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        return False
    return magnitude_ready(command, target, env, settings, log)


def tail(text, count=3):
    """The reason of a failed start, without the Python frames that precede it."""
    text = re.split(r"^(?:\w+\.)*\w*(?:Error|Exception|Died): ", text, flags=re.M)[-1]
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    lines = [x for x in lines if re.search(r"\berror\b", x, re.I)] or lines
    return clean(" / ".join(lines[-count:]), 600)


@contextlib.contextmanager
def serve(engine, target, log, context=None):
    """Run one model on a free local port with a one-time key, and always stop it.

    With a context, target is a file and the conversation memory keeps full precision.
    Otherwise target is an installed model and keeps the options that its owner chose.
    """
    title, command = NAMES[engine], locate(engine)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    env = dict(os.environ, POLYSTRATA_API_KEY=key, STRATA_API_KEY=key)
    network = ["--host", "127.0.0.1", "--port", port]
    end = Endpoint(f"http://127.0.0.1:{port}", key)
    with tempfile.TemporaryDirectory(prefix="planlock-", ignore_cleanup_errors=True) as directory:
        folder = Path(directory)
        run, settings = PREPARE[engine](command, target, network, context, env, folder)
        log(f"Arrancando {title}. La primera vez puede tardar varios minutos…")
        file = folder / "motor.log"
        start = time.monotonic()
        with file.open("xb") as output:
            proc = subprocess.Popen(
                line([str(run[0])], *run[1:]),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=HIDDEN,
                start_new_session=os.name != "nt",
            )
            watch = Guard(proc)
            try:
                watch.thread.start()
                while not loaded(engine, end, command, target, env, settings, log):
                    if proc.poll() is not None:
                        text = file.read_text(encoding="utf-8", errors="replace")
                        kind = Busy if "already running" in text else RuntimeError
                        raise kind(f"{title} no arrancó · " + tail(text))
                    if time.monotonic() - start > LOAD_S:
                        raise TimeoutError(f"{title} agotó el tiempo de carga. {settings.get('wait') or ''}".strip())
                    if engine == "magnitude" and b"server will resume when" in file.read_bytes():
                        raise Busy("Magnitude ya está abierto o actualizándose. Ciérralo y repite la medición")
                    time.sleep(0.5)
                text = file.read_text(encoding="utf-8", errors="replace")
                tuned = re.search(r"autotune profile applied \(.*?\): (.*)", text)
                if tuned:
                    settings["kv"] = option(tuned[1].split(), "--kv") or settings["kv"]
                    settings["tuned"] = True
                require(
                    not context or settings["kv"] in WHOLE,
                    f"{title} no mantuvo la precisión pedida para la memoria de la conversación",
                )
                if engine == "magnitude":
                    end.base = "/inference"
                log(f"{title} listo en {time.monotonic() - start:.0f} s")
                yield end, settings
            finally:
                watch.stop.set()
                halt(proc)
                watch.thread.join(20)
                if watch.problem:
                    raise RuntimeError(watch.problem)
    with socket.socket() as sock:
        sock.settimeout(2)
        require(
            sock.connect_ex(("127.0.0.1", port)),
            f"{title} sigue activo en el puerto {port}. Ciérralo antes de continuar.",
        )
    log(f"{title} detenido.")

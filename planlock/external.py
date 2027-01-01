"""Start and stop installed engines through their public commands. Planlock never edits their settings.

PolyStrata and Basalt open a file directly. Strata only serves models added to it beforehand.
"""

import contextlib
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

from .compare import CONTEXT, Endpoint, clean
from .engine import Watch
from .hardware import graphics, memory
from .models import paths, require

LOAD_S = 1200
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


NAMES = {"polystrata": "PolyStrata", "strata": "Strata", "basalt": "Basalt"}


def known(engine):
    """Where each installer leaves its command. Basalt is an archive without a fixed place."""
    home = Path.home()
    local = Path(os.getenv("LOCALAPPDATA") or home / "AppData" / "Local")
    if engine == "basalt":
        return []
    if os.name != "nt":
        return [home / ".local" / "bin" / engine]
    if engine == "strata":
        base = Path(os.getenv("STRATA_DATA_DIR") or local / "Strata") / "terminal"
    else:
        base = Path(os.getenv("POLYSTRATA_INSTALL_DIR") or local / "PolyStrata")
    return [base / "current" / "bin" / f"{engine}.cmd", base / "bin" / f"{engine}.cmd"]


def inside(engine, folder):
    """The command inside a folder that the user names: a source checkout or an extracted archive."""
    windows = os.name == "nt"
    if engine == "basalt":
        return [str(folder / "bin" / ("basalt.exe" if windows else "basalt"))]
    if engine == "strata":
        return [str(folder / "terminal" / "bin" / ("strata.cmd" if windows else "strata"))]
    venv = folder / "terminal" / ".venv" / ("Scripts/python.exe" if windows else "bin/python")
    return [str(venv), str(folder / "terminal" / "polystrata.py")]


def locate(engine):
    title, variable = NAMES[engine], "PLANLOCK_" + engine.upper()
    custom = os.getenv(variable)
    if custom:
        p = Path(custom).expanduser().absolute()
        command = inside(engine, p) if p.is_dir() else [str(p)]
        require(all(Path(x).is_file() for x in command), f"{variable} no apunta a {title} instalado")
        return command
    found = next((str(p) for p in known(engine) if p.is_file()), None) or shutil.which(engine)
    if not found:
        raise FileNotFoundError(f"No encuentro {title}. Instálalo o indica su carpeta en {variable}.")
    return [found]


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


def pack(name):
    """A .basalt file. Basalt does not open GGUF."""
    require(name.lower().endswith(".basalt"), "Basalt solo abre archivos .basalt, no GGUF ni modelos de Ollama")
    path = Path(name).expanduser()
    require(path.is_file(), f"No existe el archivo {name}")
    with path.open("rb") as f:
        require(f.read(8) == b"BASALTMF", "El archivo no tiene el formato de Basalt")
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
    return args, dict(kv=option(flags, "--kv"), context=size, images=bool(cfg.get("vision")))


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
    return args, dict(kv=option(flags, "--kv"), context=context, file=weights_of(flags))


def basalt(command, target, network, context, env, folder):
    """Every setting goes on the command line. The key goes in a private file, as Basalt asks."""
    secret = folder / "clave"
    secret.touch(mode=0o600)
    secret.write_text(env["STRATA_API_KEY"])
    args = ["serve", "--model", target, *network, "--max-context", context, "--kv", "fp16"]
    return [*args, "--api-key-file", secret], dict(kv="fp16", context=context)


PREPARE = {"polystrata": polystrata, "strata": strata, "basalt": basalt}


@contextlib.contextmanager
def named(path, name):
    """PolyStrata wants a .gguf name, which Ollama files lack. Lend one without copying.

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
                "No se pudo preparar el archivo para PolyStrata. Pon PLANLOCK_HOME en el disco del modelo."
            ) from exc
    try:
        yield link
    finally:
        with contextlib.suppress(OSError):
            link.unlink()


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


def loaded(end):
    try:
        state = end.get("/health")
        return state.get("service") in NAMES and bool(state.get("loaded"))
    except (OSError, ValueError, AttributeError):
        return False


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
        args, settings = PREPARE[engine](command, target, network, context, env, folder)
        log(f"Arrancando {title}. La primera vez puede tardar varios minutos…")
        file = folder / "motor.log"
        start = time.monotonic()
        with file.open("xb") as output:
            proc = subprocess.Popen(
                line(command, *args),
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
                while not loaded(end):
                    if proc.poll() is not None:
                        text = file.read_text(encoding="utf-8", errors="replace")
                        raise RuntimeError(f"{title} no arrancó · " + tail(text))
                    if time.monotonic() - start > LOAD_S:
                        raise TimeoutError(f"{title} agotó el tiempo de carga")
                    time.sleep(0.5)
                text = file.read_text(encoding="utf-8", errors="replace")
                tuned = re.search(r"autotune profile applied \(.*?\): (.*)", text)
                if tuned:
                    settings["kv"] = option(tuned[1].split(), "--kv") or settings["kv"]
                    settings["tuned"] = True
                require(
                    not context or settings["kv"] == "fp16",
                    f"{title} no mantuvo la precisión pedida para la memoria de la conversación",
                )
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

"""Start and stop an installed PolyStrata through its public command. Its own files are never edited."""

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


def locate():
    """The command that runs PolyStrata: its installed launcher or a source checkout."""
    custom = os.getenv("PLANLOCK_POLYSTRATA")
    if custom:
        p = Path(custom).expanduser().absolute()
        if p.is_dir():
            venv = p / "terminal" / ".venv"
            pythons = [venv / "Scripts" / "python.exe", venv / "bin" / "python"]
            python = next((x for x in pythons if x.is_file()), None)
            script = p / "terminal" / "polystrata.py"
            require(python and script.is_file(), "PLANLOCK_POLYSTRATA no contiene PolyStrata instalado")
            return [str(python), str(script)]
        require(p.is_file(), "PLANLOCK_POLYSTRATA no apunta a PolyStrata")
        return [str(p)]
    if os.name == "nt":
        local = os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
        base = Path(os.getenv("POLYSTRATA_INSTALL_DIR") or Path(local) / "PolyStrata")
        known = [base / "current" / "bin" / "polystrata.cmd", base / "bin" / "polystrata.cmd"]
    else:
        known = [Path.home() / ".local" / "bin" / "polystrata"]
    found = next((str(p) for p in known if p.is_file()), None) or shutil.which("polystrata")
    if not found:
        raise FileNotFoundError(
            "No encuentro PolyStrata. Instálalo o indica su carpeta en PLANLOCK_POLYSTRATA."
        )
    return [found]


def line(command, *args):
    """Windows passes a .cmd through its shell, where these characters would change the command."""
    full = [*command, *map(str, args)]
    if command[0].lower().endswith((".cmd", ".bat")):
        require(
            not any(re.search(r'[%&^!<>|"]', a) for a in full),
            "PolyStrata no admite rutas con los caracteres % & ^ ! < > |",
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


def installed(command):
    """Names of the models that PolyStrata can run now. A bracket at the end explains a broken one."""
    _, out, _ = ask(command, "--list-models")
    rows = re.findall(r"^[* ] (\S+)\s+(.*)$", out, re.M)
    return [name for name, rest in rows if not rest.rstrip().endswith("]") and "direct GGUF" not in rest]


def choose(command, wanted):
    names = installed(command)
    require(names, "PolyStrata no tiene modelos instalados. Indica un modelo GGUF o usa polystrata setup.")
    shown = ", ".join(clean(n, 60) for n in names[:8])
    if wanted:
        found = [n for n in names if n.lower() == wanted.lower()]
        require(found, f"PolyStrata no tiene ese modelo. Instalados: {shown}")
        return found[0]
    require(len(names) == 1, f"PolyStrata tiene varios modelos. Elige uno con --served: {shown}")
    return names[0]


def option(args, flag):
    """Last value of an engine option, as the engine itself reads it."""
    value = None
    for i, a in enumerate(args):
        if a == flag and i + 1 < len(args):
            value = args[i + 1]
        elif a.startswith(flag + "="):
            value = a.split("=", 1)[1]
    return value


def preview(command, args, env):
    """Ask PolyStrata what it would run, before loading anything."""
    code, out, err = ask(command, *args, "--dry-run", "--json", env=env)
    if code:
        arch = re.search(r"unsupported GGUF architecture '([^']+)'", err)
        require(
            not arch,
            f"PolyStrata no admite la arquitectura {clean(arch[1], 40) if arch else ''} de este modelo. "
            "Admite Qwen3.6, Qwen4 y Gemma 4, entre otras.",
        )
        lines = [x for x in err.splitlines() if x.strip()]
        raise ValueError("PolyStrata no puede abrirlo · " + clean(lines[-1] if lines else code, 400))
    try:
        plan = json.loads(out[out.index("{") :])
        cfg = plan["config"]
        flags = [str(a) for a in cfg.get("args") or []]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Versión de PolyStrata no reconocida. Actualízala.") from exc
    size = option(flags, "--max-context")
    require(
        size is None or size.isdecimal() and int(size) >= CONTEXT,
        f"PolyStrata usaría un contexto de {size} tokens y la comparación necesita {CONTEXT}",
    )
    return dict(
        kv=option(flags, "--kv"),
        context=int(size) if size else None,
        images=bool(cfg.get("vision")),
    )


@contextlib.contextmanager
def named(path, name):
    """PolyStrata wants a .gguf name, which Ollama files lack. Lend them one without copying."""
    if path.suffix.lower() == ".gguf":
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
    """PolyStrata manages its own VRAM. Watch what can hang or overheat the computer."""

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
        return state.get("service") in ("strata", "polystrata") and bool(state.get("loaded"))
    except (OSError, ValueError, AttributeError):
        return False


def tail(text):
    """The reason of a failed start, without the Python frames that precede it."""
    text = re.split(r"^(?:\w+\.)*\w*(?:Error|Exception|Died): ", text, flags=re.M)[-1]
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return clean(" / ".join(lines[-3:]), 600)


@contextlib.contextmanager
def serve(target, log, context=None):
    """Run one model on a free local port with a one-time key, and always stop it.

    With a context, target is a file and the conversation memory keeps full precision.
    Otherwise target is an installed model and keeps the options that its owner chose.
    """
    command = locate()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    env = dict(os.environ, POLYSTRATA_API_KEY=key, STRATA_API_KEY=key)
    args = ["serve", target, "--host", "127.0.0.1", "--port", port]
    if context:
        args += ["--context", context, "--kv", "fp16"]
        env["STRATA_PROFILE"] = "lossless"
    settings = preview(command, args, env)
    log("Arrancando PolyStrata. La primera vez puede tardar varios minutos…")
    end = Endpoint(f"http://127.0.0.1:{port}", key)
    with tempfile.TemporaryDirectory(prefix="planlock-", ignore_cleanup_errors=True) as directory:
        file = Path(directory) / "polystrata.log"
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
                        raise RuntimeError("PolyStrata no arrancó · " + tail(text))
                    if time.monotonic() - start > LOAD_S:
                        raise TimeoutError("PolyStrata agotó el tiempo de carga")
                    time.sleep(0.5)
                text = file.read_text(encoding="utf-8", errors="replace")
                tuned = re.search(r"autotune profile applied \(.*?\): (.*)", text)
                if tuned:
                    settings["kv"] = option(tuned[1].split(), "--kv") or settings["kv"]
                    settings["tuned"] = True
                require(
                    not context or settings["kv"] == "fp16",
                    "PolyStrata no mantuvo la precisión pedida para la memoria de la conversación",
                )
                log(f"PolyStrata listo en {time.monotonic() - start:.0f} s")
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
            f"PolyStrata sigue activo en el puerto {port}. Ciérralo antes de continuar.",
        )
    log("PolyStrata detenido.")

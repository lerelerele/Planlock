"""Opt-in provisioning. Never fetch weights just to list or predict a plan."""

import hashlib
import io
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from .hardware import locate
from .models import ALIAS, paths, require

RELEASE = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13815/llama-b13815-bin-win-vulkan-x64.zip"
)
SIZE = 31229020
EXPECTED = "c030a95651ca5daf5d8a56636f00d94f67fc97779bd26741fb53b320a956a07b"


def setup():
    try:
        return locate()
    except FileNotFoundError:
        pass
    require(not os.environ.get("PLANLOCK_SERVER"), "Revisa la ruta PLANLOCK_SERVER")
    require(
        os.name == "nt" and platform.machine().lower() in ("amd64", "x86_64"),
        "Indica la ruta de llama-server compatible mediante PLANLOCK_SERVER",
    )
    home = paths()[0]
    target = home / "engine"
    home.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RELEASE, timeout=90) as response:
        payload = response.read(SIZE + 1)
    require(
        len(payload) == SIZE and hashlib.sha256(payload).hexdigest() == EXPECTED,
        "La descarga del motor no coincide con la versión verificada",
    )
    with tempfile.TemporaryDirectory(dir=home) as tmp, zipfile.ZipFile(io.BytesIO(payload)) as z:
        staging = Path(tmp) / "engine"
        staging.mkdir()
        for row in z.infolist():
            name = Path(row.filename).name
            if name == "llama-server.exe" or name.lower().endswith((".dll", ".txt")):
                with (staging / name).open("xb") as f:
                    f.write(z.read(row))
        require((staging / "llama-server.exe").is_file(), "Falta el ejecutable")
        if target.exists():
            # The program is missing from it. Keep the rest aside instead of deleting it.
            target.rename(home / f"engine-incompleto-{int(time.time())}")
        staging.rename(target)
    try:
        return locate()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"El motor se ha instalado, pero llama-server.exe ha desaparecido de {target}. "
            "Mira el historial de protección de tu antivirus."
        ) from exc


def pull(name):
    require(
        ALIAS.fullmatch(name) and ":" in name,
        "Para descargar indica una etiqueta explícita, por ejemplo qwen2.5-coder:14b",
    )
    exe = shutil.which("ollama")
    require(exe, "Falta el cliente Ollama. Indica un archivo GGUF local o configura PLANLOCK_MODELS.")
    env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434")
    subprocess.run([exe, "pull", name], check=True, env=env, stdout=sys.stderr)

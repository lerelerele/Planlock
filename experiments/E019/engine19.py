"""Fetch only the measured Windows Vulkan build. No weight download or system changes."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13815/llama-b13815-bin-win-vulkan-x64.zip"
SHA256 = "c030a95651ca5daf5d8a56636f00d94f67fc97779bd26741fb53b320a956a07b"
SIZE = 31229020


def install(target):
    if target.exists():
        raise FileExistsError("Usa una carpeta nueva para el motor")
    with urllib.request.urlopen(URL, timeout=90) as r:
        content = r.read(SIZE+1)
    if len(content)!=SIZE or hashlib.sha256(content).hexdigest()!=SHA256:
        raise ValueError("El archivo descargado no coincide con la versión probada")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        target.mkdir(parents=True)
        for part in archive.namelist():
            name=Path(part).name
            if name in ("llama-server.exe","llama-bench.exe") or name.endswith((".dll",".txt")):
                with (target/name).open("xb") as file:
                    file.write(archive.read(part))
    meta = dict(browser_download_url=URL,name=URL.split("/")[-1],size=SIZE,digest="sha256:"+SHA256)
    (target/"origin.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("target",type=Path)
    install(p.parse_args().target)

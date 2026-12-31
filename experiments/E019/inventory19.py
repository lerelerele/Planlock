"""Read local GGUF metadata and tensor offsets. Never load the weights into Python."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import urllib.request

MIB = 2**20
GIB = 2**30
MODEL = "qwen2.5-coder:32b-instruct"
MOE = "gpt-oss:20b"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def api(path, body=None, timeout=15):
    data = None if body is None else json.dumps(body).encode()
    return HTTP.open(urllib.request.Request("http://127.0.0.1:11434/api/" + path, data=data,
                                            headers={"Content-Type": "application/json"}), timeout=timeout)


def get(path, body=None, timeout=15):
    with api(path, body, timeout) as reply:
        return json.load(reply)


def write(file, value):
    with Path(file).open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2, allow_nan=False, ensure_ascii=False)


def read(file):
    return json.loads(Path(file).read_text(encoding="utf-8-sig"))


def local_gguf(model):
    require(model in (MODEL, MOE), "Modelo local no reconocido")
    base = Path(os.environ.get("OLLAMA_MODELS", Path.home()/".ollama"/"models"))
    name, tag = model.split(":")
    manifest = base/"manifests"/"registry.ollama.ai"/"library"/name/tag
    raw = manifest.read_bytes()
    layer, = [x for x in json.loads(raw)["layers"] if x["mediaType"] == "application/vnd.ollama.image.model"]
    require(re.fullmatch("sha256:[a-f0-9]{64}", layer["digest"]), "Identificador de pesos incorrecto")
    path = base/"blobs"/layer["digest"].replace(":", "-")
    require(path.is_file() and path.stat().st_size == layer["size"], "Tamaño del GGUF inesperado")
    return path, hashlib.sha256(raw).hexdigest(), layer["digest"]


def tensors(path):
    size = path.stat().st_size
    with path.open("rb") as file:
        def number(fmt):
            return struct.unpack("<"+fmt, file.read(struct.calcsize("<"+fmt)))[0]

        def text():
            n = number("Q")
            require(n < 2**20, "Cadena demasiado larga")
            return file.read(n).decode("utf-8")

        def skip(typ, n=1):
            require(n <= size, "Metadatos fuera de rango")
            if typ == 8:
                for _ in range(n):
                    file.seek(number("Q"), 1)
            elif typ == 9:
                require(n == 1, "Matriz anidada")
                item, count = number("I"), number("Q")
                require(item != 9, "Matriz anidada")
                skip(item, count)
            else:
                require(0 <= typ <= 12, "Tipo GGUF desconocido")
                file.seek((1,1,2,2,4,4,4,1,0,0,8,8,8)[typ]*n, 1)
            require(file.tell() <= size, "Cabecera truncada")

        require(file.read(4) == b"GGUF" and number("I") in (2,3), "Se necesita GGUF v2/v3")
        count, fields = number("Q"), number("Q")
        require(0 < count <= 200000 and fields <= 200000, "Inventario fuera de rango")
        align = 32
        for _ in range(fields):
            key, typ = text(), number("I")
            if key == "general.alignment":
                require(typ == 4, "Alineación inválida")
                align = number("I")
                require(0 < align <= 65536 and align % 8 == 0, "Alineación inválida")
            else:
                skip(typ)
        index = []
        for _ in range(count):
            name, dims = text(), number("I")
            require(1 <= dims <= 4, "Dimensión inválida")
            shape = [number("Q") for _ in range(dims)]
            dtype, offset = number("I"), number("Q")
            index.append((offset, name, dtype, shape))
        start = ((file.tell()+align-1)//align)*align
    index.sort()
    require(index[0][0] == 0 and len({x[1] for x in index}) == count, "Índice de tensores inválido")
    items = []
    for i, (offset, name, dtype, shape) in enumerate(index):
        end = index[i+1][0] if i+1 < count else size-start
        require(offset % align == 0 and offset < end <= size-start, "Posición inválida")
        items.append(dict(name=name, offset=start+offset, size=end-offset, dtype=dtype, shape=shape))
    return start, items


def inspect(model=MODEL):
    path, stamp, blob = local_gguf(model)
    entry, = [x for x in get("tags")["models"] if x["name"] == model]
    require(entry["digest"].removeprefix("sha256:") == stamp, "Ollama y el manifiesto local difieren")
    meta = get("show", dict(model=model))["model_info"]
    arch = meta["general.architecture"]
    require(arch == ("qwen2" if model == MODEL else "gptoss"), "Arquitectura inesperada")
    def field(name):
        return meta[arch+"."+name]
    start, weights = tensors(path)
    layers = [0]*field("block_count")
    other = {}
    experts = []
    for w in weights:
        match = re.fullmatch(r"blk\.(\d+)\..+", w["name"])
        if match:
            layers[int(match[1])] += w["size"]
        else:
            other[w["name"]] = w["size"]
        if "_exps." in w["name"]:
            experts.append(w)
    require(min(layers) > 0 and len(layers) == (64 if model == MODEL else 24), "Número de bloques inesperado")
    result = dict(model=model, manifest=stamp, blob=blob, arch=arch, bytes=path.stat().st_size,
                  quant=entry["details"]["quantization_level"], parameters=meta["general.parameter_count"],
                  metadata_bytes=start, tensors=len(weights), layers=layers, other=other,
                  max_context=field("context_length"), disk_free=shutil.disk_usage(path.parent).free)
    if model == MODEL:
        dim = field("embedding_length") // field("attention.head_count")
        result["kv_bytes_per_token_per_layer"] = 2 * 2 * dim * field("attention.head_count_kv")
    else:
        require(experts, "Faltan los expertos en el GGUF")
        result.update(expert_count=field("expert_count"), active=field("expert_used_count"),
                      expert_bytes=sum(x["size"] for x in experts), expert_tensors=experts)
    require(start+sum(layers)+sum(other.values()) == result["bytes"], "No cuadran los tamaños")
    return result


def memory():
    if os.name != "nt":
        raise RuntimeError("Medición de memoria disponible implementada para Windows")
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (key, ctypes.c_uint64) for key in ("total","free","limit","commit","vtotal","vfree","reserved")]
    s = Status()
    s.length = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError()
    return dict(ram_total=s.total, ram_free=s.free, commit_free=s.commit)


def resources():
    fields = "name,memory.total,memory.free,utilization.gpu,driver_version,temperature.gpu"
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields, "--format=csv,noheader,nounits"],
                                   text=True, timeout=10).strip().splitlines()
    require(len(rows) == 1, "Este ensayo requiere una GPU")
    name,total,free,util,driver,temp = [x.strip() for x in rows[0].split(",")]
    return dict(**memory(), gpu=name, vram_total=int(total)*MIB, vram_free=int(free)*MIB,
                util=int(util), driver=driver, temp=int(temp))


if __name__ == "__main__":
    import sys
    info = dict(ollama=get("version"), system=resources(), dense=inspect(), sparse=inspect(MOE))
    for key in ("dense","sparse"):
        r = info[key]
        print(r["model"], r["tensors"], len(r["layers"]), round(r["bytes"]/GIB,3), r["quant"], r["other"])
    print(info["sparse"]["expert_tensors"][:6], info["sparse"]["expert_bytes"]/GIB)
    print(info["system"])
    if len(sys.argv)>1:
        write(sys.argv[1], info)

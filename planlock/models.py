"""Resolve exact names locally and inspect GGUF without loading any weights."""

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

MIB = 1 << 20
ROOT = Path(__file__).resolve().parents[1]
PILOT = Path(os.environ.get("PLANLOCK_DATA", ROOT.parent / "Planlock-datos")).expanduser() / "E019"
# The local 20B copy has a chat template compatible with the measured server.
PILOT_MODELS = {"gpt-oss:20b": "gpt20.gguf", "gpt-oss:120b": "120b/gpt-oss-120b-MXFP4.gguf"}
# Ollama keeps the host in the name of the models that it downloads from Hugging Face.
ALIAS = re.compile(
    r"(?:(?:hf|huggingface)\.co/(?=[^/]+/))?"
    r"[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)?(?::[a-z0-9][a-z0-9_.-]*)?",
    re.I,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def paths():
    default = PILOT.parent / "cli" if PILOT.is_dir() else Path.home() / ".planlock"
    base = Path(os.environ.get("PLANLOCK_HOME", default)).expanduser()
    models = Path(os.environ.get("PLANLOCK_MODELS", base / "models")).expanduser()
    return base.resolve(), models.resolve()


@contextlib.contextmanager
def workspace(parent):
    """A temporary folder whose files can be moved to parent.

    On Windows, the folders of tempfile are private, and so are the files moved out of them. What an
    administrator installs would be hidden from the normal windows of the same person.
    """
    folder = parent / f"tmp-{secrets.token_hex(8)}"
    folder.mkdir()
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def catalog():
    """Only enumerate paths. Do not query or start a running Ollama service."""
    entries = {}
    ollama = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama" / "models")).expanduser()
    top = ollama / "manifests"
    hosts = ("registry.ollama.ai", "hf.co", "huggingface.co")
    for manifest in (m for host in hosts for m in sorted((top / host).glob("*/*/*"))):
        host, owner, model, tag = manifest.relative_to(top).parts
        name = f"{owner}/{model}:{tag}"
        if host != hosts[0]:
            name = f"{host}/{name}"
        elif owner == "library":
            name = f"{model}:{tag}"
        if not ALIAS.fullmatch(name):
            continue
        try:
            if manifest.stat().st_size > 4 * MIB:
                continue
            layers = json.loads(manifest.read_bytes())["layers"]
            if any(row.get("mediaType", "").endswith((".adapter", ".projector")) for row in layers):
                continue
            (layer,) = (
                row for row in layers if row["mediaType"] == "application/vnd.ollama.image.model"
            )
            digest = layer["digest"]
            if not re.fullmatch("sha256:[0-9a-f]{64}", digest):
                continue
            blob = ollama / "blobs" / digest.replace(":", "-")
            if blob.is_file() and blob.stat().st_size == layer["size"]:
                entries[name.lower()] = blob
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            continue
    for name, relative in PILOT_MODELS.items():
        p = PILOT / relative
        if p.is_file():
            entries[name] = p
    folder = paths()[1]
    for p in sorted(folder.glob("*.gguf")):
        if p.is_file():
            entries.setdefault(p.stem.lower(), p)
    # A slash in a model id is a namespace. On Windows the tag is stored as a filename.
    for p in sorted(folder.glob("*/*.gguf")):
        name = p.parent.name + ":" + p.stem
        if ALIAS.fullmatch(name) and p.is_file():
            entries[name.lower()] = p
    return entries


def resolve(name):
    if name.lower().endswith(".gguf") or Path(name).is_absolute():
        p = Path(name).expanduser()
        require(p.is_file(), f"No existe el archivo {name}")
        return p.resolve()
    entries = catalog()
    key = name.lower()
    if ":" not in key and key not in entries:
        key += ":latest"
    if key not in entries:
        raise LookupError(
            f"Modelo local desconocido: {name}. Consulta planlock --list o indica la ruta de un GGUF."
        )
    return entries[key].resolve()


@dataclass(frozen=True)
class Model:
    path: Path
    arch: str
    layers: tuple
    experts: int
    active: int
    expert_bytes: int
    size: int
    head: int
    max_context: int
    kv: int
    output: int
    file_type: int
    rope_offset: int = 0
    alignment: int = 32
    index_end: int = 0
    table: int = 0
    kv_heads: tuple = ()
    types: tuple = ()  # (tensor type code, bytes)
    tied: int = 0  # Word table that the engine copies to the GPU when there is no separate output.
    step: int = 0  # Upper bound of the working memory for each token read at once, in bytes.

    @property
    def weights(self):
        return self.size - self.head


PER_LAYER = (".attention.head_count_kv", ".attention.sliding_window_pattern")
# GGUF v2/v3 scalar codes. Strings and arrays are length-prefixed.
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def inspect(path):
    size = path.stat().st_size
    with path.open("rb") as f:

        def number(fmt):
            data = f.read(struct.calcsize("<" + fmt))
            require(len(data) == struct.calcsize("<" + fmt), "Cabecera GGUF truncada")
            return struct.unpack("<" + fmt, data)[0]

        def skip(n):
            require(n <= size - f.tell(), "Campo GGUF fuera de límites")
            f.seek(n, 1)

        def string(limit=4096):
            n = number("Q")
            require(n <= limit and n <= size - f.tell(), "Cadena GGUF fuera de límites")
            return f.read(n).decode("utf-8")

        require(f.read(4) == b"GGUF" and number("I") in (2, 3), "Se necesita un GGUF v2/v3 de texto")
        count, fields = number("Q"), number("Q")
        require(0 < count <= 200_000 and fields <= 200_000, "Inventario GGUF fuera de rango")
        meta = {}
        rope_offset = 0
        kv_heads = ()
        rows = {}
        vocabulary = 0
        for _ in range(fields):
            key, t = string(), number("I")
            if t in _SCALAR:
                meta[key] = number(_SCALAR[t])
            elif t == 8:
                if key == "general.architecture":
                    meta[key] = string(256)
                else:
                    skip(number("Q"))
            elif t == 9:
                typ, n = number("I"), number("Q")
                if key == "tokenizer.ggml.tokens":
                    vocabulary = n
                if key == "qwen35.rope.dimension_sections" and typ == 5 and n == 3:
                    pos = f.tell()
                    if [number("i") for _ in range(3)] == [11, 11, 10]:
                        rope_offset = pos - 8
                elif key == "qwen35.attention.head_count_kv" and typ == 4 and 0 < n <= 8192:
                    pos = f.tell()
                    values = tuple(number("I") for _ in range(n))
                    meta[key] = max(values)
                    kv_heads = (pos - 16, values)
                elif typ in (4, 5, 7) and n <= 8192 and key.endswith(PER_LAYER):
                    rows[key] = [number(_SCALAR[typ]) for _ in range(n)]
                elif typ == 8:
                    require(n <= 4_000_000, "Tabla GGUF excesiva")
                    for _ in range(n):
                        skip(number("Q"))
                else:
                    require(typ in _SCALAR, "Array GGUF no admitido")
                    skip(n * struct.calcsize("<" + _SCALAR[typ]))
            else:
                raise ValueError("Tipo de metadato GGUF no admitido")
        arch = meta.get("general.architecture")
        require(
            isinstance(arch, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+", arch),
            "Arquitectura GGUF inválida",
        )
        require(meta.get("split.count", 1) == 1, "Esta versión necesita un GGUF de un solo archivo")
        align = meta.get("general.alignment", 32)
        require(
            type(align) is int and 8 <= align <= 65536 and not align & (align - 1),
            "Alineación GGUF inválida",
        )
        table = f.tell()
        offsets, kinds = [], {}
        for _ in range(count):
            name, dims = string(), number("I")
            require(1 <= dims <= 4, "Dimensión GGUF inválida")
            skip(8 * dims)
            kinds[name] = number("I")
            offsets.append((number("Q"), name))
        index_end = f.tell()
        start = (index_end + align - 1) // align * align

    def prop(k, default=0):
        v = meta.get(arch + "." + k, default)
        require(type(v) is int and v >= 0, f"Metadato GGUF inválido: {k}")
        return v

    blocks = prop("block_count")
    require(0 < blocks <= 8192, "Modelo sin bloques de texto compatibles")
    offsets.sort()
    require(
        offsets[0][0] == 0 and len(set(k for _, k in offsets)) == count, "Índice de tensores inválido"
    )
    layers = [0] * blocks
    types = {}
    output = experts = words = 0
    separate = "output.weight" in kinds
    for (offset, name), (end, _) in zip(offsets, offsets[1:] + [(size - start, "")], strict=True):
        require(offset % align == 0 and offset < end, "Tensores GGUF truncados o solapados")
        types[kinds[name]] = types.get(kinds[name], 0) + end - offset
        match = re.match(r"blk\.(\d+)\.", name)
        if match:
            idx = int(match[1])
            require(idx < blocks, "Índice de bloque GGUF inválido")
            layers[idx] += end - offset
        if "_exps." in name:
            experts += end - offset
        if name == "token_embd.weight" and not separate:
            words = end - offset
        if name.startswith(("output.", "output_norm.")):
            output += end - offset
    require(all(layers), "Hay bloques GGUF sin tensores")
    heads = prop("attention.head_count")
    dim = prop("embedding_length") // max(1, heads)
    width = prop("attention.key_length", dim) + prop("attention.value_length", dim)
    # Approximation for a full, unquantized KV cache. Runtime memory is also monitored.
    # Some families give these values layer by layer, and use narrower heads in the sliding layers.
    # Those keep less than the whole context, so this is still an upper bound.
    per_layer = rows.get(arch + ".attention.head_count_kv", ())
    if len(per_layer) != blocks or min(per_layer) < 0:
        per_layer = [prop("attention.head_count_kv", heads)] * blocks
    sliding = rows.get(arch + ".attention.sliding_window_pattern", ())
    if len(sliding) != blocks:
        sliding = [False] * blocks
    narrow = prop("attention.key_length_swa") + prop("attention.value_length_swa") or width
    kv = 2 * sum(n * (narrow if s else width) for n, s in zip(per_layer, sliding, strict=True))
    pad = rope_offset if arch == "qwen35" and prop("rope.dimension_count") == 64 else 0
    return Model(
        path,
        arch,
        tuple(layers),
        prop("expert_count"),
        prop("expert_used_count"),
        experts,
        size,
        start,
        prop("context_length"),
        kv,
        output,
        meta.get("general.file_type", -1),
        pad,
        align,
        index_end,
        table,
        kv_heads,
        tuple(sorted(types.items())),
        words,
        4 * (vocabulary + 16 * prop("embedding_length")) if vocabulary else 0,
    )


def file_id(path):
    """Fast invalidation, not an integrity proof. Include changes inside header and tail."""
    st = path.stat()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for pos in sorted({0, max(0, st.st_size // 2 - 32768), max(0, st.st_size - 65536)}):
            f.seek(pos)
            h.update(f.read(65536))
    return [str(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, h.hexdigest()]

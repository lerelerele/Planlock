"""Text-only compatibility copy for the 3-section Ollama Qwen3.5 export."""

import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

from .models import MIB, file_id, inspect, paths, require
from .tuning import digest, save


def text_index(model, header):
    """Keep the text tensors byte-for-byte, with offsets relative to the new payload."""
    at = model.table
    records = []
    for _ in range(struct.unpack_from("<Q", header, 8)[0]):
        length = struct.unpack_from("<Q", header, at)[0]
        name = header[at + 8 : at + 8 + length]
        at += 8 + length
        dims = struct.unpack_from("<I", header, at)[0]
        end = at + 8 + 8 * dims
        offset = struct.unpack_from("<Q", header, end)[0]
        records.append((offset, name, header[at:end]))
        at = end + 8
    require(at == model.index_end, "Índice GGUF inconsistente")
    records.sort()
    entries, ranges, size = [], [], 0
    for i, (start, name, info) in enumerate(records):
        end = records[i + 1][0] if i + 1 < len(records) else model.weights
        if name.startswith((b"v.", b"mtp.")):
            continue
        if name.startswith(b"blk.") and name.endswith(b".ssm_dt"):
            name += b".bias"
        entries.append(struct.pack("<Q", len(name)) + name + info + struct.pack("<Q", size))
        if ranges and ranges[-1][1] == start:
            ranges[-1] = ranges[-1][0], end
        else:
            ranges.append((start, end))
        size += end - start
    return entries, ranges, size


def text_header(model, header):
    pos = model.rope_offset
    require(header[pos : pos + 20] == struct.pack("<Qiii", 3, 11, 11, 10), "Secciones RoPE inesperadas")
    edits = [(pos, pos + 20, struct.pack("<Qiiii", 4, 11, 11, 10, 0))]
    if model.kv_heads:
        start, values = model.kv_heads
        # Only the full-attention layers have KV heads in this hybrid export.
        n = max(values)
        require(
            n > 0
            and len(values) == len(model.layers)
            and all(v == (n if i % 4 == 3 else 0) for i, v in enumerate(values)),
            "Distribución de atención de Qwen3.5 desconocida",
        )
        edits.append((start, start + 16 + 4 * len(values), struct.pack("<II", 4, n)))
    entries, ranges, size = text_index(model, header)
    meta = bytearray(header[: model.table])
    struct.pack_into("<Q", meta, 8, len(entries))
    for start, end, value in sorted(edits, reverse=True):
        meta[start:end] = value
    return meta + b"".join(entries), ranges, size


def adapt(model, host, log):
    # See llama.cpp b13815 conversion/qwen.py and Ollama compatmigrate/qwen35.go.
    if not model.rope_offset or "build 13815," not in host.version:
        return model
    source = file_id(model.path)
    folder = paths()[0] / "compat" / digest(source)
    target = folder / "qwen35.gguf"
    receipt = folder / "verified.json"
    if receipt.is_file() and target.is_file():
        try:
            r = json.loads(receipt.read_bytes())
            if (
                r["checksum"] == digest(r["content"])
                and r["content"].get("adapter") == 2
                and r["content"]["source"] == source
                and r["content"]["target"] == file_id(target)
            ):
                log("Qwen3.5 · copia de texto verificada, sin visión ni MTP")
                return inspect(target)
        except (OSError, ValueError, TypeError, KeyError):
            pass
    require(model.index_end <= 128 * MIB, "Cabecera demasiado grande para crear una copia compatible")
    folder.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(folder).free > model.size + 1024 * MIB,
        "Sin espacio para una copia compatible independiente de Qwen3.5",
    )
    log("Qwen3.5 · preparando una copia local para texto, sin visión ni MTP")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "weights.gguf"
        hasher = hashlib.sha256()
        with model.path.open("rb") as f, path.open("xb") as out:
            header, ranges, size = text_header(model, f.read(model.index_end))
            out.write(header)
            out.write(bytes((-out.tell()) % model.alignment))
            for start, end in ranges:
                f.seek(model.head + start)
                while start < end:
                    block = f.read(min(4 * MIB, end - start))
                    require(block, "El modelo se truncó durante la copia")
                    out.write(block)
                    hasher.update(block)
                    start += len(block)
        copied = inspect(path)
        require(
            not copied.rope_offset
            and copied.layers == model.layers
            and copied.weights == size
            and file_id(model.path) == source,
            "La copia no conserva el inventario original",
        )
        with path.open("rb") as f:
            f.seek(copied.head)
            check = hashlib.sha256()
            for block in iter(lambda: f.read(4 * MIB), b""):
                check.update(block)
        require(check.digest() == hasher.digest(), "El contenido de los pesos no coincide")
        os.replace(path, target)
    save(
        receipt, dict(adapter=2, source=source, target=file_id(target), tensor_sha256=check.hexdigest())
    )
    return inspect(target)

"""Full checksums of the weights and the precision actually stored in them."""

import hashlib
import json
import re

from .models import MIB, file_id, paths, require
from .tuning import digest, save

# Tensor type codes of llama.cpp b13815 (ggml.h).
TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
    17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0",
    43: "F8_E4M3",
}  # fmt: skip
NAMED = re.compile(
    r"(?<![a-z0-9])(bf16|fp?16|fp?32|mxfp4|nvfp4|q[458]_[01]|q\d_k)(?:_[a-z]+)?(?![a-z0-9])", re.I
)


def precision(model):
    """Share of the weight bytes stored in each type, largest first."""
    total = sum(size for _, size in model.types)
    rows = sorted(model.types, key=lambda row: -row[1])
    return {TYPES.get(code, f"tipo {code}"): round(100 * size / total, 1) for code, size in rows}


def requested(name):
    found = NAMED.findall(re.split(r"[\\/]", name)[-1])
    return found[-1].upper().replace("FP16", "F16").replace("FP32", "F32") if found else None


def check_precision(name, model, accepted, log):
    """The name is a promise. Stop when the weights are stored in something else."""
    wanted, actual = requested(name), precision(model)
    main = next(iter(actual))
    if wanted and wanted != main:
        text = f"El nombre indica {wanted}, pero los pesos están sobre todo en {main}"
        # Q4_K_M and similar recipes mix types by design, so they only get a notice.
        require(accepted or wanted.endswith("_K"), text + ". Añade --accept-precision para continuar.")
        log("Aviso · " + text)
    return actual


def sha256(path, log=lambda text: None):
    h, done, size, shown = hashlib.sha256(), 0, path.stat().st_size, 0
    with path.open("rb") as f:
        while block := f.read(8 * MIB):
            h.update(block)
            done += len(block)
            if size > 4096 * MIB and done * 4 // size > shown:
                shown = done * 4 // size
                log(f"  {shown * 25} %")
    return h.hexdigest()


def published(path):
    """Ollama names each blob after the digest of its published manifest."""
    match = re.fullmatch(r"sha256-([0-9a-f]{64})", path.name)
    return match[1] if match else None


def recorded(store):
    try:
        doc = json.loads(store.read_bytes())
        row = doc["content"]
        if doc["checksum"] == digest(row) and re.fullmatch("[0-9a-f]{64}", row["sha256"]):
            return row
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def verify(model, log, force=False, expected=None):
    """Read every byte once per file version. Later runs reuse the record until the file changes."""
    path = model.path
    store = paths()[0] / "integrity" / (digest(str(path)) + ".json")
    identity, old = file_id(path), recorded(store)
    reference = expected or published(path)
    same = bool(old and old["file"] == identity)
    if same and not force:
        value = old["sha256"]
    else:
        log(f"Comprobando los pesos completos · {path.stat().st_size / 2**30:.2f} GiB")
        value = sha256(path, log)
        require(file_id(path) == identity, "Los pesos han cambiado durante la comprobación")
    require(
        not reference or value == reference,
        "Los pesos no coinciden con la huella esperada. Vuelve a descargar el modelo.",
    )
    require(
        not (same and value != old["sha256"]),
        "El contenido de los pesos ha cambiado sin que cambie la fecha del archivo. Posible corrupción.",
    )
    if old and old["sha256"] != value and not reference:
        log("Aviso · el archivo es distinto del que se comprobó la última vez")
    if not same:
        save(store, dict(file=identity, sha256=value))
    source = "indicada" if expected else "publicada" if reference else "propia"
    return dict(sha256=value, reference=source)

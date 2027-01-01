"""Choose between the installed engines with measurements, and remember them.

llama.cpp is the reference. Another engine replaces it only with a clear advantage, the same file, no fewer
right answers and the conversation memory at full precision.
"""

import contextlib
import http.client
import json
import os
import subprocess
import time
from pathlib import Path

from . import __version__, compare, external
from .models import paths, require
from .tuning import digest, save
from .workloads import PROFILES

OWN = "llama.cpp"
DAY = 24 * 3600
# What an engine says about a model lasts. A failed trial may have had a passing cause.
REFUSED, FAILED = 30 * DAY, DAY
PROBLEMS = (OSError, ValueError, RuntimeError, LookupError, subprocess.SubprocessError, http.client.HTTPException)


class Unsuitable(ValueError):
    """The engine cannot run this model as asked."""


def identity(engine, version=None):
    """Changes when the engine is updated. Planlock's own engine also depends on Planlock."""
    if engine == OWN:
        return digest([__version__, version])
    files = []
    for name in external.locate(engine):
        path = Path(name).resolve()
        files.append([str(path), path.stat().st_size, path.stat().st_mtime_ns])
    return digest(files)


def rivals(allow, log):
    """Installed engines that open GGUF files."""
    names = []
    for engine in external.found():
        if engine in external.COMPRESSED and not allow:
            log(
                f"{external.NAMES[engine]} está instalado, pero comprime la memoria de la conversación. "
                "No lo tengo en cuenta salvo con --accept-compression."
            )
        else:
            names.append(engine)
    return names


def note(engine, code, sha, allow):
    """Where the reason not to use an engine with a model is kept."""
    return paths()[0] / "eleccion" / (digest([engine, code, sha, allow, compare.digest(compare.machine())]) + ".json")


def refusal(file):
    try:
        doc = json.loads(file.read_bytes())
        row = doc["content"]
        if doc["checksum"] == digest(row) and 0 <= time.time() - row["at"] < row["lasts"]:
            return str(row["reason"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def known(engine, code, sha, context):
    """A stored measurement that still describes this engine, file and computer."""
    for row in compare.stored()[0]:
        settings = row.get("settings") or {}
        if (
            row["engine"].lower() == engine
            and row.get("identity") == code
            and row["weights"]["sha256"] == sha
            and row["rounds"] > 1
            and (settings.get("context") or 0) >= context
        ):
            return row
    return None


def trial(engine, code, path, name, args, log):
    """Start an engine, check that it keeps the precision, measure it and stop it."""
    try:
        ready = False
        with external.launch(engine, path, name, log, args.context) as (end, settings):
            require(
                args.accept_compression or settings["kv"] in external.WHOLE,
                f"Comprime la memoria de la conversación ({settings['kv']})",
            )
            origin = compare.weights(name, settings.get("file") or end.weights_path(), log)
            ready = True
            return measured(engine, code, end, name, origin, args, log, settings)
    except (ValueError, LookupError) as exc:
        if ready:
            raise
        raise Unsuitable(str(exc)) from exc


def measured(engine, code, end, name, origin, args, log, settings):
    log(f"Midiendo {engine} · {compare.clean(name, 120)}")
    rounds = max(2, args.rounds or 3)
    result = compare.run(end, rounds, log)
    settings = {k: v for k, v in settings.items() if k not in ("file", "served")}
    return compare.keep(engine, name, origin, rounds, None, result, settings, code)


def right(row):
    return sum(v == "correcta" for v in row["checks"].values())


def pick(own, rows, uses=None, metric="balanced"):
    """The row to use. A tie, or any doubt, stays with the reference."""
    if own:
        rows = [r for r in rows if right(r) >= right(own)]
    if not rows:
        return own
    best = min(rows, key=lambda r: compare.score(r, uses, metric))
    return best if own is None or compare.beats(best, own, uses, metric) else own


def decide(names, path, name, sha, args, log, own):
    """Measure what is missing. own() measures the reference, or is None when it cannot run the model."""
    rows, refused = [], {}
    for engine in names:
        title = external.NAMES[engine]
        code = identity(engine)
        file = note(engine, code, sha, args.accept_compression)
        row = None if args.refresh else known(engine, code, sha, args.context)
        reason = None if args.refresh or row else refusal(file)
        if not row and not reason:
            try:
                row = trial(engine, code, path, name, args, log)
            except external.Busy as exc:
                reason = str(exc)
            except PROBLEMS as exc:
                reason = compare.clean(exc, 400)
                lasts = REFUSED if isinstance(exc, Unsuitable) else FAILED
                with contextlib.suppress(OSError):
                    save(file, dict(reason=reason, at=int(time.time()), lasts=lasts))
            if reason:
                log(f"{title} descartado · {reason}")
        if row:
            rows.append(row)
        else:
            refused[engine] = reason
    reference = own() if own and rows else None
    uses = PROFILES[args.profile]
    winner = pick(reference, rows, uses, args.metric)
    return dict(
        engine=winner["engine"] if winner else OWN if own else None,
        measured=[r for r in (reference, *rows) if r],
        refused=refused,
        uses=list(uses),
        metric=args.metric,
    )


def explain(decision):
    """Lines that say what was compared and why one was chosen."""
    lines, rows, engine = [], decision["measured"], decision["engine"]
    uses, metric = decision["uses"], decision["metric"]
    for row in rows:
        parts = [f"{n} {row['uses'][n]['median']['total_ms'] / 1000:.2f} s" for n in uses]
        lines.append(
            f"{'*' if row['engine'] == engine else ' '} {row['engine']} · {' · '.join(parts)} · "
            f"{right(row)} de {len(row['checks'])} comprobaciones"
        )
    for other, reason in decision["refused"].items():
        lines.append(f"  {other} · descartado · {reason}")
    chosen = next((r for r in rows if r["engine"] == engine), None)
    rest = [r for r in rows if r is not chosen]
    if chosen and rest and all(compare.beats(chosen, r, uses, metric) for r in rest):
        why = "es claramente el más rápido"
    elif engine == OWN and rest:
        why = "ningún otro tiene una ventaja clara con las mismas respuestas correctas"
    elif engine == OWN:
        why = "ningún otro motor instalado puede abrir este modelo como se pide"
    elif any(r["engine"] == OWN for r in rest):
        why = f"responde antes que {OWN}"
    else:
        why = f"{OWN} no puede abrir este modelo"
    lines.append(f"Motor elegido · {engine} · {why}.")
    if decision["refused"]:
        lines.append("Con --refresh vuelvo a probar los descartados.")
    return lines

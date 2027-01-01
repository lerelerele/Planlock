"""Calibrate only viable plans. Stored data is evidence, never executable arguments."""

import hashlib
import http.client
import json
import math
import os
import tempfile
import time
from pathlib import Path

from . import __version__
from .engine import METRICS, Incompatible, benchmark, serve
from .hardware import graphics, memory, samples
from .models import file_id, paths, require
from .planner import BATCHES, candidates, fits, widen
from .workloads import PROFILES


def reserve():
    """Lock one byte for the lifetime of the CLI. The OS releases it after a crash."""
    home = paths()[0]
    home.mkdir(parents=True, exist_ok=True)
    fp = (home / "session.lock").open("a+b")
    try:
        fp.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fp.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fp.close()
        raise RuntimeError("Otra sesión de Planlock está activa. Espera a que termine.") from exc
    return fp


def fingerprint(host, model, options):
    identity = dict(
        schema=2,
        application=__version__,
        model=file_id(model.path),
        machine=host.identity(),
        protocol=options,
    )
    return digest(identity)


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def save(file, value):
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False, mode="w", encoding="utf-8") as f:
        name = Path(f.name)
        try:
            json.dump(
                dict(content=value, checksum=digest(value)),
                f,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
        except BaseException:
            f.close()
            name.unlink(missing_ok=True)
            raise
    try:
        os.replace(name, file)
    finally:
        name.unlink(missing_ok=True)


def score(row, metric, profile):
    """Lower is better. With several uses each weighs the same, whatever its duration."""
    medians = [row["workloads"][name]["median"] for name in PROFILES[profile]]
    if metric == "generation":
        return -sum(math.log(m["decode_tps"]) for m in medians)
    return sum(math.log(m["wall_ms"]) for m in medians)


def signatures(row):
    """Only the control must match. Longer free text can diverge between devices."""
    return row["control"]


def answers(row):
    return [r["output"] for name in sorted(row["workloads"]) for r in row["workloads"][name]["rows"]]


def differences(results):
    """Free answers that differ from the first placement, out of all those compared."""
    first, *others = map(answers, results)
    pairs = [pair for other in others for pair in zip(first, other, strict=True)]
    return sum(a != b for a, b in pairs), len(pairs)


def valid(row, options):
    return (
        isinstance(row["plan"], dict)
        and isinstance(row["placement"], dict)
        and all(type(row["cost_mib"][k]) is int and row["cost_mib"][k] >= 0 for k in ("ram", "commit"))
        and len(signatures(row)) == 2
        and set(row["workloads"]) == set(options["workloads"])
        and all(len(use["rows"]) == options["rounds"] for use in row["workloads"].values())
        and all(isinstance(s, str) and len(s) == 64 for s in signatures(row) + answers(row))
        and all(0 < use["median"][k] < math.inf for use in row["workloads"].values() for k in METRICS)
    )


def load(file, key, options):
    try:
        if file.stat().st_size > 4 * 1024 * 1024:
            return None
        obj = json.loads(file.read_bytes())
        data = obj["content"]
        if (
            obj["checksum"] == digest(data)
            and data["key"] == key
            and data["protocol"] == options
            and data["results"]
            and all(valid(row, options) for row in data["results"])
            and all(signatures(row) == signatures(data["results"][0]) for row in data["results"])
        ):
            return data
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
        pass
    return None


def enough(plan, host, row=None):
    if not fits(plan, host):
        return False
    m = memory()
    if m.free < plan.ram_need or m.commit < plan.commit_need:
        return False
    mapping = host.monitored(plan.devices)
    try:
        cards = samples(host, mapping, graphics()) if mapping else {}
    except ValueError:
        return False
    if any(
        cards[i][3] < need or cards[i][4] >= 80
        for d, need in zip(plan.devices, plan.gpu_need, strict=True)
        for i in mapping.get(d, ())
    ):
        return False
    if row:
        # Keep a reserve based on consumption observed during the trial.
        delta = row["cost_mib"]
        if m.free < delta["ram"] + 2048 or m.commit < delta["commit"] + 1536:
            return False
        if any(x[3] < delta.get(f"gpu{i}", 0) + 512 for i, x in cards.items()):
            return False
    return True


def best(data, plans, host, metric="balanced", profile="auto"):
    ordered = sorted(data["results"], key=lambda r: score(r, metric, profile))
    for row in ordered:
        for p in plans:
            if row["plan"] == p.record() and enough(p, host, row):
                return p, row
    return None


def measure_plan(exe, host, model, plan, options):
    m = memory()
    before = dict(ram=m.free, commit=m.commit)
    mapping = host.monitored(plan.devices)
    if mapping:
        before.update({f"gpu{i}": g[3] for i, g in samples(host, mapping, graphics()).items()})
    with serve(exe, model, host, plan, options["context"], counters=True) as session:
        metrics = benchmark(session, options)
    cost = {k: max(0, v - metrics["minimum_free_mib"].get(k, v)) for k, v in before.items()}
    return dict(plan=plan.record(), cost_mib=cost, **metrics)


def calibrate(exe, host, model, options, log, refresh=False, metric="balanced", profile="auto"):
    """The profile only selects. One full measurement serves every profile without repeating it."""
    wanted_uses = PROFILES[profile]
    if not refresh:
        for names in dict.fromkeys((PROFILES["auto"], wanted_uses)):
            known = dict(options, workloads=list(names))
            code = fingerprint(host, model, known)
            old = load(paths()[0] / "profiles" / (code + ".json"), code, known)
            if old:
                previous = [r["plan"] for r in old["results"]]
                plans = candidates(model, host, options["context"], previous)
                choice = best(old, plans, host, metric, profile)
                if choice:
                    return (*choice, old, True)
    options = dict(options, workloads=list(wanted_uses))
    key = fingerprint(host, model, options)
    store = paths()[0] / "profiles" / (key + ".json")
    old = load(store, key, options)
    plans = candidates(model, host, options["context"])
    require(
        plans, "Sin margen de memoria para un reparto seguro. Libera RAM o VRAM o reduce el contexto."
    )
    accepted, failed = [], []

    def attempt(plan):
        log(f"Prueba {len(accepted) + len(failed) + 1} · {plan.label}")
        try:
            require(enough(plan, host), "Ha disminuido la memoria libre")
            row = measure_plan(exe, host, model, plan, options)
            require(valid(row, options), "Métricas incompletas")
            if accepted:
                require(
                    signatures(accepted[0]) == signatures(row),
                    "La salida de control cambia con este reparto",
                )
            row["measured_at"] = int(time.time())
            accepted.append(row)
            for name, use in row["workloads"].items():
                m = use["median"]
                log(f"  {name} · {m['decode_tps']:.2f} tok/s · primer token {m['first_ms']:.0f} ms")
        except Incompatible:
            raise
        except (ValueError, OSError, RuntimeError, KeyError, http.client.HTTPException) as exc:
            failed.append(dict(label=plan.label, reason=str(exc)))
            log("  Descartado · " + str(exc))
            return None
        return row

    wanted = options["limit"]
    for plan in plans:
        if len(accepted) >= wanted:
            break
        attempt(plan)
    # Short questions fit in the smallest batch, so a chat profile has nothing to gain.
    if accepted and wanted > 1 and wanted_uses != ("chat",):
        fastest = min(accepted, key=lambda r: score(r, "balanced", profile))
        base = next(p for p in plans if p.record() == fastest["plan"])
        for batch in BATCHES[1:]:
            wide = widen(base, model, options["context"], batch)
            if not wide or not fits(wide, host):
                break
            plans.append(wide)
            row = attempt(wide)
            # Keep going only while it clearly helps.
            gain = 0.02 * len(wanted_uses)
            if not row or score(row, "balanced", profile) > score(fastest, "balanced", profile) - gain:
                break
            fastest = row
    require(accepted, "Ninguna prueba válida. " + (failed[-1]["reason"] if failed else ""))
    require(fingerprint(host, model, options) == key, "Los pesos han cambiado durante la prueba")
    data = dict(
        key=key, protocol=options, measured_at=int(time.time()), results=accepted, discarded=failed
    )
    # A busy desktop must not erase a good configuration measured with more headroom.
    if old and not refresh:
        for previous in old["results"]:
            if all(previous["plan"] != x["plan"] for x in accepted) and signatures(
                previous
            ) == signatures(accepted[0]):
                previous.setdefault("measured_at", old["measured_at"])
                accepted.append(previous)
    choice = best(data, plans, host, metric, profile)
    require(choice, "Los perfiles medidos ya no tienen margen suficiente")
    save(store, data)
    return (*choice, data, False)

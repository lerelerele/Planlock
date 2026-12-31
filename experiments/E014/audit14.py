"""Audit Planlock E0.14 trials offline, including both ranks and all recorded steps."""
import math
from protocol import VERSION, read, require, setup, stamp, write
from report13 import profile, summarize, audit as audit13


def trial(root, rep, key):
    folder = root / f"{rep}-{key}"
    require(not (folder / "failure.json").exists(), f"Fallo registrado en {folder.name}")
    return [read(folder / f"rank{i}.json") for i in range(2)]


def startup_reserve(records, gpu):
    if gpu:
        return max(r["startup_reserved"] for rows in records for r in rows)
    return None


def audit(root, schedule=None, steps=None):
    cfg = read(root / "config.json")
    spec = read(root / "plan.json")
    hw = read(root / "hardware.json")
    require(cfg == setup(spec, hw, len(cfg["schedule"])), "Protocolo o equipo diferente")
    require(spec["world"] == 2 and len(spec["plans"][0]["units"]) == 11, "Carga incorrecta")
    if schedule is None:
        schedule = cfg["schedule"]
    else:
        cfg = dict(cfg, steps=steps)
    gpu = cfg["gpu"]
    reps = [x["rep"] for x in schedule]
    base = [trial(root, rep, "base") for rep in reps]
    require(len({b[0]["outputs"][0]["digest"] for b in base}) == len(base), "Entradas repetidas")
    for rows in base:
        for i, row in enumerate(rows):
            device = hw["devices"][i]["model"] if gpu else "CPU"
            require(row["torch"] == hw["torch"] and row["device"] == device and
                    row["init"] == base[0][i]["init"], "Cambio de equipo, software o pesos")
    results = {}
    for key in schedule[0]["order"]:
        records = [trial(root, rep, key) for rep in reps]
        rows = [profile(cur, ref, cfg, key, rep, spec)
                for cur, ref, rep in zip(records, base, reps, strict=True)]
        result = summarize(rows, cfg["plans"][key], gpu)
        result["startup_reserve"] = startup_reserve(records, gpu)
        result["samples_ms"] = [t for row in rows for t in row["samples"]]
        results[key] = result
    require(results["base"]["fsdp_calls"] == 32, "Control FSDP inesperado")
    return dict(phase=VERSION, gpu=gpu, fingerprint=cfg["fingerprint"], rounds=len(base),
                parameters=base[0][0]["parameters"], memory_metric="cuda_allocated" if gpu else "cpu_tracked",
                devices=[r["device"] for r in base[0]], results=results)


def digest(root):
    return stamp({p.relative_to(root).as_posix(): read(p)
                  for p in root.rglob("*.json") if p != root / "complete.json"})


def finish(root, seconds):
    require(math.isfinite(seconds) and seconds > 0, "Duración de calibración incorrecta")
    result = audit(root)
    write(root / "complete.json", dict(report=result, seconds=seconds, digest=digest(root)))
    return result


def load_calibration(root):
    stored = read(root / "complete.json")
    require(stored["digest"] == digest(root), "Los datos han cambiado desde la calibración")
    report = audit(root)
    require(report == stored["report"], "El resumen no coincide con los registros")
    require(math.isfinite(stored["seconds"]) and stored["seconds"] > 0, "Tiempo inválido")
    return dict(report, calibration_seconds=stored["seconds"])


def load(root):
    cfg = read(root / "config.json")
    if cfg["schema"] != "E0.13":
        return load_calibration(root)
    report = audit13(root)
    require(report == read(root / "summary.json"), "Los registros de E0.13 no coinciden con el resumen")
    for key, result in report["results"].items():
        records = [trial(root, rep, key) for rep in range(report["rounds"])]
        result["startup_reserve"] = startup_reserve(records, report["gpu"])
    return report

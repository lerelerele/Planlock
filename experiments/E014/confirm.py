"""Freeze a comparison, run it on new batches, and audit independent session folders."""
import argparse
import random
import statistics
from pathlib import Path
from protocol import VERSION, read, require, stamp, write
from audit14 import audit, digest, load_calibration, trial
from tune import GOALS, improvement, recommend, violations


def freeze(root, goal, budget, smoke=False):
    report = load_calibration(root)
    decision = recommend(report, **budget)
    chosen = decision["goals"][goal]
    if smoke:
        key = chosen["best_observed"]
        require(key is not None and key != "base" and chosen["default"] == "base",
                "La verificación funcional exige una alternativa y un control viables")
        proposal = dict(key=key, reference="base", scope="smoke")
    else:
        require(report["gpu"] and chosen["proposal"] is not None,
                "No hay una propuesta de GPU que supere el umbral para este objetivo")
        proposal = chosen["proposal"]
    return dict(schema=VERSION, fingerprint=report["fingerprint"], source=digest(root),
                goal=goal, budget=decision["budget"], proposal=proposal, smoke=smoke,
                sessions=1 if smoke else 5, blocks=1 if smoke else 2, steps=5 if smoke else 10,
                threshold_pct=5, required_positive=4)


def schedule(lock, session):
    require(type(session) is int and 1 <= session <= lock["sessions"], "Número de sesión inválido")
    proposal = lock["proposal"]
    keys = list(dict.fromkeys(["base", proposal["reference"], proposal["key"]]))
    random.Random(140100 + session).shuffle(keys)
    start = 80 if lock["smoke"] else 100 + 2 * (session - 1)
    return [dict(rep=start + i, order=keys if i == 0 else keys[::-1]) for i in range(lock["blocks"])]


def validate_lock(root, lock):
    require(lock == freeze(root, lock["goal"], lock["budget"], lock["smoke"]),
            "La comparación ha cambiado desde la calibración")


def evaluate(lock, report, session):
    goal = lock["goal"]
    key, ref = (lock["proposal"][x] for x in ("key", "reference"))
    rows = report["results"]
    selected, control = rows[key], rows[ref]
    pairs = list(zip(selected["samples_ms"], control["samples_ms"], strict=True))
    require(lock["smoke"] or len(pairs) == 20, "Faltan pares")
    paired = [100 * (b - a) / b for a, b in pairs]
    forbidden = {k: failures for k in (key, ref)
                 if (failures := violations(rows[k], rows["base"], lock["budget"]))}
    gain = statistics.median(paired) if goal == "speed" else improvement(goal, selected, control)
    return dict(session=session, pairs=len(pairs), gain_pct=gain, paired_time_gain_pct=statistics.median(paired),
                violations=forbidden, selected=selected, reference=control)


def inspect(root, lock, out, session):
    for name in ("config.json", "hardware.json", "plan.json"):
        require(read(out / name) == read(root / name), "Se cambió el equipo o la carga")
    require(read(out / "lock.json") == lock, "Decisión distinta")
    order = schedule(lock, session)
    require(read(out / "schedule.json") == order, "Cambió el orden de los bloques")
    report = audit(out, order, lock["steps"])
    old = read(root / "config.json")["schedule"]
    calibration = [trial(root, item["rep"], "base") for item in old]
    for item in order:
        for i, row in enumerate(trial(out, item["rep"], "base")):
            require(row["init"] == calibration[0][i]["init"], "Cambió el modelo")
            require(all(row["outputs"][0]["digest"] != batch[i]["outputs"][0]["digest"]
                        for batch in calibration), "Se reutilizó un lote de calibración")
    return evaluate(lock, report, session)


def run(root, lock, out, session):
    from machine import hardware
    from measure import run_trial
    validate_lock(root, lock)
    order = schedule(lock, session)
    require(not out.resolve().is_relative_to(root.resolve()), "Usa un destino separado de la calibración")
    cfg = read(root / "config.json")
    require(hardware(cfg["gpu"]) == read(root / "hardware.json"), "Recalibrar en este equipo")
    out.mkdir(parents=True)
    for name in ("config.json", "hardware.json", "plan.json"):
        write(out / name, read(root / name))
    write(out / "lock.json", lock)
    write(out / "schedule.json", order)
    for item in order:
        for key in item["order"]:
            run_trial(out, dict(cfg, steps=lock["steps"]), key, item["rep"])
    summary = inspect(root, lock, out, session)
    write(out / "session.json", summary)
    print("Pares verificados", summary["pairs"], "· exclusiones", summary["violations"])
    if lock["smoke"]:
        print("Verificación funcional sin valor de confirmación.")


def aggregate(lock, rows):
    require(not lock["smoke"] and len(rows) == 5 and sorted(r["session"] for r in rows) == [1, 2, 3, 4, 5]
            and all(r["pairs"] == 20 for r in rows), "Se necesitan cinco sesiones diferentes de veinte pares")
    gains = [r["gain_pct"] for r in rows]
    valid = not any(r["violations"] for r in rows)
    positive = sum(g > 0 for g in gains)
    median = statistics.median(gains)
    passed = valid and median >= lock["threshold_pct"] and positive >= lock["required_positive"]
    return dict(goal=lock["goal"], proposal=lock["proposal"], pairs=100,
                session_gains_pct=gains, median_gain_pct=median,
                range_pct=[min(gains), max(gains)], positive_sessions=positive,
                within_budget=valid, meets_threshold=passed,
                independence="Separate runtime sessions must be verified by the operator")


def combine(root, lock, folders):
    validate_lock(root, lock)
    require(not lock["smoke"] and len(folders) == 5, "Se necesitan cinco sesiones de GPU")
    rows = []
    first_outputs = set()
    for folder in folders:
        stored = read(folder / "session.json")
        current = inspect(root, lock, folder, stored["session"])
        require(current == stored, "Resumen de sesión alterado")
        rows.append(current)
        for item in schedule(lock, current["session"]):
            first_outputs.add(trial(folder, item["rep"], "base")[0]["outputs"][0]["digest"])
    require(len(first_outputs) == 10, "Lotes repetidos entre sesiones")
    return aggregate(lock, sorted(rows, key=lambda x: x["session"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    commands = p.add_subparsers(dest="cmd", required=True)
    f = commands.add_parser("freeze")
    f.add_argument("run", type=Path)
    f.add_argument("lock", type=Path)
    f.add_argument("--goal", choices=GOALS, required=True)
    f.add_argument("--smoke", action="store_true")
    for option in ("allocated-mib", "reserved-mib", "slowdown-pct"):
        f.add_argument("--" + option, type=float)
    s = commands.add_parser("session")
    s.add_argument("run", type=Path)
    s.add_argument("lock", type=Path)
    s.add_argument("number", type=int)
    s.add_argument("out", type=Path)
    c = commands.add_parser("combine")
    c.add_argument("run", type=Path)
    c.add_argument("lock", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("folders", type=Path, nargs=5)
    a = p.parse_args()
    if a.cmd == "freeze":
        require(not a.lock.resolve().is_relative_to(a.run.resolve()), "Guardar la decisión fuera de la calibración")
        budget = dict(allocated_mib=a.allocated_mib, reserved_mib=a.reserved_mib, slowdown_pct=a.slowdown_pct)
        write(a.lock, freeze(a.run, a.goal, budget, a.smoke))
    elif a.cmd == "session":
        run(a.run.resolve(), read(a.lock), a.out.resolve(), a.number)
    else:
        require(not a.out.resolve().is_relative_to(a.run.resolve()), "Guardar el resultado fuera de la calibración")
        write(a.out, combine(a.run, read(a.lock), a.folders))

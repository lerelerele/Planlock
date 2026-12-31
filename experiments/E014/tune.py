"""Constrained selection for a fixed training workload, with offline replay."""
import argparse
import math
from pathlib import Path
from protocol import MIB, MANUAL, read, require, write
from audit14 import load

GOALS = ("speed", "memory", "communication")
LABELS = dict(speed="Tiempo", memory="Memoria", communication="Comunicación")


def allocated(r):
    return max(r["peak"], r["startup"] or 0)


def reserved(r):
    return max(r["reserve"] or 0, r["startup_reserve"] or 0)


def limits(gpu, allocated_mib=None, reserved_mib=None, slowdown_pct=None):
    for value in (allocated_mib, reserved_mib):
        require(value is None or (math.isfinite(value) and value > 0), "Límite de memoria inválido")
    require(gpu or reserved_mib is None, "La reserva CUDA no se mide en CPU")
    require(slowdown_pct is None or (math.isfinite(slowdown_pct) and slowdown_pct >= 0),
            "Tolerancia de tiempo inválida")
    return dict(allocated_mib=allocated_mib, reserved_mib=reserved_mib, slowdown_pct=slowdown_pct)


def violations(row, base, budget):
    reasons = []
    if row["overruns"]:
        reasons.append("control_por_proceso")
    if budget["allocated_mib"] is not None and allocated(row) > budget["allocated_mib"] * MIB:
        reasons.append("asignada")
    if budget["reserved_mib"] is not None and reserved(row) > budget["reserved_mib"] * MIB:
        reasons.append("reservada")
    if budget["slowdown_pct"] is not None and row["median_ms"] > base["median_ms"] * (1 + budget["slowdown_pct"] / 100):
        reasons.append("tiempo")
    return reasons


def rank_key(goal, r):
    # Saved inputs are counted once per rank at the FSDP interface.
    time, peak, pool = r["median_ms"], allocated(r), reserved(r)
    if goal == "speed":
        return time, peak, pool
    if goal == "memory":
        return peak, pool, time
    return -r["saved_inputs"], time, peak, pool


def improvement(goal, candidate, reference):
    metric = {"speed": lambda r: r["median_ms"], "memory": allocated,
              "communication": lambda r: r["saved_inputs"]}[goal]
    a, b = metric(candidate), metric(reference)
    if goal == "communication":
        return None  # Report absolute saved input bytes, not percent of a zero baseline.
    return 100 * (b - a) / b


def compare(results, key, ref, goal):
    if not key or not ref:
        return None
    r, control = results[key], results[ref]
    return dict(reference=ref, gain_pct=improvement(goal, r, control),
                step_delta_pct=100 * (r["median_ms"] / control["median_ms"] - 1),
                peak_delta_bytes=allocated(r) - allocated(control),
                reserve_delta_bytes=(reserved(r) - reserved(control)) if r["reserve"] is not None else None,
                fsdp_delta_calls=r["fsdp_calls"] - control["fsdp_calls"],
                extra_saved_input_bytes=r["saved_inputs"] - control["saved_inputs"])


def choose(results, eligible, goal):
    require(goal in GOALS, "Objetivo desconocido")
    ranked = sorted(eligible, key=lambda k: (rank_key(goal, results[k]), k != "base", k not in MANUAL, k))
    best = next(iter(ranked), None)
    manual = next((k for k in ranked if k in MANUAL), None)
    default = "base" if "base" in ranked else None
    vs_manual = compare(results, best, manual, goal)
    vs_base = compare(results, best, "base", goal)
    proposal = None
    if not best:
        status = "no_fit"
    elif best == "base":
        status = "keep_base"
    elif goal == "communication":
        status = "tradeoff_only"
    elif manual is None:
        status = "capacity_unverified"
    elif best != manual and vs_manual["gain_pct"] >= 5:
        proposal = dict(key=best, reference=manual, scope="versus_best_manual")
        status = "needs_confirmation"
    elif default is None:
        status = "capacity_unverified"
    elif best == manual and vs_base["gain_pct"] >= 5:
        proposal = dict(key=best, reference="base", scope="manual_versus_base")
        status = "needs_confirmation"
    else:
        status = "below_threshold"
    return dict(best_observed=best, best_manual=manual, default=default, status=status,
                vs_base=vs_base, vs_manual=vs_manual, proposal=proposal, confirmed=False)


def recommend(report, allocated_mib=None, reserved_mib=None, slowdown_pct=None):
    budget = limits(report["gpu"], allocated_mib, reserved_mib, slowdown_pct)
    results = report["results"]
    rejected = {}
    for key, row in results.items():
        reasons = violations(row, results["base"], budget)
        if key == "torch_match":
            reasons.append("repeticion_manual")
        if key == "compact" and "torch_match" in results and violations(results["torch_match"], results["base"], budget):
            reasons.append("repeticion_fuera_de_limites")
        if reasons:
            rejected[key] = reasons
    eligible = sorted(set(results) - set(rejected))
    goals = {goal: choose(results, eligible, goal) for goal in GOALS}
    if not report["gpu"] or report["phase"] == "E0.13":
        for choice in goals.values():
            if choice["proposal"]:
                choice.update(proposal=None, status="exploratory_only")
    return dict(source=report["phase"], metric=report["memory_metric"], fingerprint=report.get("fingerprint"),
                calibration_seconds=report.get("calibration_seconds"), budget=budget, eligible=eligible,
                rejected=rejected, goals=goals)


def show(report, decision, goal=None):
    print("Planlock E0.14 · exploración con", report["phase"], "·", report["memory_metric"])
    for k, r in sorted(report["results"].items()):
        pool = f"{reserved(r)/MIB:.2f}" if report["gpu"] else "n/d"
        state = "viable" if k in decision["eligible"] else ", ".join(decision["rejected"][k])
        print(f'{k:12} | {r["median_ms"]:7.2f} ms | pico {allocated(r)/MIB:6.2f} MiB | '
              f'reserva {pool} MiB | {r["fsdp_calls"]} FSDP | {state}')
    if not decision["eligible"]:
        print("Ninguna política cumple los límites. No se debe aplicar ninguna.")
        return
    for name in ([goal] if goal else GOALS):
        d = decision["goals"][name]
        print(f'{LABELS[name]} · mejor observada {d["best_observed"]} · mejor manual {d["best_manual"] or "ninguna"}'
              f' · tiempo frente al control {d["vs_base"]["step_delta_pct"]:+.2f} %')
        if d["proposal"]:
            print("  Pendiente de confirmación frente a", d["proposal"]["reference"])
    print("Se conserva el control." if "base" in decision["eligible"] else "Control fuera de límites. Sin aplicación automática.")
    print("Esta exploración no confirma una mejora.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--allocated-mib", type=float)
    p.add_argument("--reserved-mib", type=float)
    p.add_argument("--slowdown-pct", type=float)
    p.add_argument("--goal", choices=GOALS)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    report = load(a.run)
    decision = recommend(report, a.allocated_mib, a.reserved_mib, a.slowdown_pct)
    plans = read(a.run / "config.json")["plans"]
    for entry in decision["goals"].values():
        entry["configuration"] = plans.get(entry["best_observed"])
    show(report, decision, a.goal)
    if a.out:
        require(not a.out.resolve().is_relative_to(a.run.resolve()), "Guardar la decisión fuera de los datos originales")
        write(a.out, decision)

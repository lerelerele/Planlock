"""Recheck the traces without accessing the server. Separate cold starts from generation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from bench19 import TOKENS, prompt, safe
from inventory19 import GIB, MODEL, read, require, write
from placement import BATCH, CTX, budget, choose, feasible, predict


def stamp(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def identity(state):
    return {k:state[k] for k in ("gpu", "driver", "ram_total", "vram_total")}


def check_trial(cfg, key, trace, inputs):
    info, runtime = cfg["model"], cfg["runtime"]
    require(trace["key"] == key and trace["plan"] == (None if key=="auto" else predict(info,key)),
            "No coincide la propuesta")
    before = trace["before"]
    b = budget(before)
    plans = feasible(info,b,allow_disk=cfg["allow_disk"])
    require(plans and (key=="auto" or key in [p["layers"] for p in plans]), "Recursos iniciales insuficientes")
    used = trace["resident"]
    require(used["name"] == MODEL and used["digest"].removeprefix("sha256:")==runtime["manifest"] and
            used["context_length"]==CTX and 0 < used["size_vram"] < used["size"], "Residencia incoherente")
    rows, states = trace["rows"],trace["resources"]
    require(len(rows) == len(states) and 1 <= len(rows) <= len(inputs), "Mediciones incompletas")
    require(all(identity(s) == identity(cfg["resources"][0]) for s in before+states), "Cambio de equipo")
    for i, row in zip(inputs[:len(rows)],rows,strict=True):
        require(row["index"]==i and row["input_sha256"]==hashlib.sha256(prompt(i).encode()).hexdigest(),
                "Entrada inesperada")
        require(re.fullmatch("[0-9a-f]{64}",row["output_sha256"]), "Huella inválida")
        require(0 < row["tokens"] <= TOKENS and row["eval_ns"]>0 and
                row["tps"]==row["tokens"]*1e9/row["eval_ns"] and math.isfinite(row["tps"]), "Tasa alterada")
        require(0 < row["ttft_ms"] <= row["wall_ms"] < math.inf and
                row["eval_ns"]/1e6 <= row["wall_ms"]+1, "Tiempos incoherentes")
    issues = []
    if not all(safe(s) for s in states) or trace.get("stopped"):
        issues.append("memory_or_temperature")
    if len(rows) != len(inputs):
        issues.append("incomplete")
    if any(row["tokens"] != TOKENS for row in rows):
        issues.append("length")
    warm = rows[1:]
    return dict(valid=not issues, issues=issues, warm=len(warm), first_ms=rows[0]["ttft_ms"],
                first_tps=rows[0]["tps"], gpu_bytes=used["size_vram"], host_bytes=used["size"]-used["size_vram"],
                min_ram_free=min(s["ram_free"] for s in states), min_gpu_free=min(s["vram_free"] for s in states),
                min_commit_free=min(s["commit_free"] for s in states),
                median_tps=median(r["tps"] for r in warm) if warm else None,
                median_ttft_ms=median(r["ttft_ms"] for r in warm) if warm else None,
                median_wall_ms=median(r["wall_ms"] for r in warm) if warm else None)


def same_output(left, right):
    def pairs(trace):
        return [(r["input_sha256"],r["output_sha256"],r["tokens"]) for r in trace["rows"]]
    return pairs(left)==pairs(right)


def audit(root):
    root = Path(root)
    cfg = read(root/"config.json")
    info, runtime = cfg["model"], cfg["runtime"]
    require(cfg["phase"]=="screen" and cfg["tokens"]==TOKENS and cfg["inputs"]==[0,1,2,3], "Matriz inesperada")
    require(runtime["model"]==MODEL and runtime["context"]==CTX and runtime["batch"]==BATCH
            and all(runtime[k]==info[k] for k in ("model","manifest","blob","quant")), "Cambia el modelo")
    require(len(info["layers"])==64 and info["kv_bytes_per_token_per_layer"]==4096 and
            sum(info["layers"])+sum(info["other"].values())+info["metadata_bytes"]==info["bytes"],
            "Inventario incorrecto")
    require(cfg["order"]==choose(info,budget(cfg["resources"]),allow_disk=cfg["allow_disk"]),
            "Repartos incorrectos")
    traces, stats = {}, {}
    for key in cfg["order"]:
        path = root/f"{key}.json"
        error = root/f"error-{key}.json"
        if error.exists():
            require(not path.exists() and read(error)["key"] == key,"Registro ambiguo")
            stats[str(key)] = dict(valid=False, issues=["error"])
            continue
        row = read(path)
        traces[str(key)] = row
        stats[str(key)] = check_trial(cfg,key,row,cfg["inputs"])
    ref = traces.get("auto")
    valid_control = stats["auto"]["valid"]
    for k,s in stats.items():
        if s["valid"] and k!="auto" and valid_control and not same_output(traces[k],ref):
            s["valid"] = False
            s["issues"].append("different_output")
    viable = [k for k,s in stats.items() if s["valid"]]
    ranked = sorted(viable, key=lambda k:(-stats[k]["median_tps"],stats[k]["median_ttft_ms"]))
    best = ranked[0] if ranked else None
    alt = next((k for k in ranked if k!="auto"),None)
    return dict(runtime=runtime, hardware=identity(cfg["resources"][0]), digest=stamp([cfg,traces,stats]),
                stats=stats, best_observed=best, manual=alt, default="auto" if valid_control else None,
                can_compare=bool(valid_control and alt), confirmed=False)


def show(report):
    for k,r in report["stats"].items():
        if "gpu_bytes" not in r:
            print(k,"fallo de ejecución")
            continue
        speed = f"{r['median_tps']:.3f}" if r["warm"] else "n/d"
        delay = f"{r['median_ttft_ms']:.0f}" if r["warm"] else "n/d"
        print(f"{k:5} | GPU {r['gpu_bytes']/GIB:.2f} GiB | resto {r['host_bytes']/GIB:.2f} GiB | "
              f"RAM libre mínima {r['min_ram_free']/GIB:.2f} GiB | {speed} t/s | primer token {delay} ms | "
              + ("válida" if r["valid"] else ", ".join(r["issues"])))
    print("Mejor tasa observada",report["best_observed"] or "sin medición válida")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    result=audit(args.folder)
    show(result)
    if args.out:
        write(args.out,result)

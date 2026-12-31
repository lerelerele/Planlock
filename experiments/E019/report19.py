"""Audit llama.cpp trials offline and record the challenger before retesting."""
import argparse
import hashlib
import math
from pathlib import Path
import re
from statistics import median

from audit19 import identity, same_output, stamp
from mapping19 import native_plan, options, verify_placement
from bench19 import TOKENS, prompt, safe
from inventory19 import GIB, MIB, read, require, write, MOE, MODEL
from placement import BATCH, CTX, budget, choose, predict

MARGIN = 0.05


def check(cfg, key, trace, inputs):
    system = identity(cfg["resources"][0])
    require(trace["key"]==key, "Prueba de otra política")
    b = budget(trace["before"])
    require(not b["busy"], "Equipo ocupado antes de la prueba")
    if type(key) is int:
        estimate = (native_plan if cfg.get("planner",1)==2 else predict)(cfg["info"],key)
        require(estimate["ram_need"] <= b["ram_free"] and estimate["gpu_need"] <= b["vram_free"],
                "El reparto excedía el presupuesto")
    if cfg["info"]["model"]==MODEL and trace["placement"]["offloaded"]:
        verify_placement(cfg["info"],trace["placement"],key)
    rows = trace["rows"]
    states = trace["resources"]
    require(len(states)==len(rows) and 1 <= len(rows) <= len(inputs), "Mediciones incompletas")
    require(all(identity(s)==system for s in trace["before"]+[trace["ready"]]+states), "Cambio de equipo")
    require(0 < trace["load_ms"] < math.inf, "Inicio sin medir")
    for idx, row in zip(inputs[:len(rows)],rows,strict=True):
        require(row["index"]==idx and hashlib.sha256(prompt(idx).encode()).hexdigest()==row["input_sha256"],
                "Entrada distinta")
        require(re.fullmatch("[0-9a-f]{64}",row["output_sha256"]), "Huella errónea")
        require(row["tokens"]==TOKENS and row["eval_ms"]>0 and
                row["tps"]==1000*TOKENS/row["eval_ms"],"Tasa o longitud incorrecta")
        require(0 < row["ttft_ms"] <= row["wall_ms"] < math.inf and
                row["wall_ms"]+2 >= row["eval_ms"] and row["prompt_tokens"]>0, "Tiempo inválido")
        require(row["cached"] in (None,0),"Reutilización de la entrada")
    issues = []
    if len(rows) != len(inputs):
        issues.append("incomplete")
    if trace.get("stopped") or not all(safe(s) for s in states):
        issues.append("memory_or_temperature")
    warm = rows[1:]
    def middle(f):
        return median(f(r) for r in warm) if warm else None
    # The first token is part of prompt evaluation. Count only the remaining intervals.
    return dict(valid=not issues,issues=issues,load_s=trace["load_ms"]/1000,warm=len(warm),
                first_ms=rows[0]["ttft_ms"],min_gpu_free=min(s["vram_free"] for s in states),
                min_ram_free=min(s["ram_free"] for s in states),
                gpu_delta=b["vram_free"]-min(s["vram_free"] for s in states),
                ram_delta=b["ram_free"]-min(s["ram_free"] for s in states),
                median_tps=middle(lambda r:1000*(r["tokens"]-1)/r["eval_ms"]),
                ttft_ms=middle(lambda r:r["ttft_ms"]),wall_ms=middle(lambda r:r["wall_ms"]),
                observed=trace["placement"])


def audit(root):
    root = Path(root)
    cfg = read(root/"config.json")
    runtime, info = cfg["runtime"],cfg["info"]
    require(runtime["context"]==CTX and runtime["batch"]==BATCH and runtime["tokens"]==TOKENS
            and runtime["backend"]=="Vulkan" and runtime["threads"]==8 and cfg["inputs"]==[0,1,2,3],
            "Ajustes inesperados")
    require(info["model"] in (MODEL,MOE) and
            all(runtime[k]==info[k] for k in ("model","manifest","blob")), "Cambió la identidad")
    require(info["metadata_bytes"]+sum(info["layers"])+sum(info["other"].values())==info["bytes"],
            "Inventario incompleto")
    require(cfg.get("planner",1) in (1,2),"Versión de selector desconocida")
    chooser = options if cfg.get("planner",1)==2 else choose
    keys = chooser(info,budget(cfg["resources"])) if runtime["model"]==MODEL else ["moe_auto","moe_tiers"]
    require(cfg["order"]==keys and len(keys)>1, "Matriz inesperada")
    results, traces = {}, {}
    for key in keys:
        stored, error = root/f"{key}.json", root/f"error-{key}.json"
        name = str(key)
        if error.exists():
            require(not stored.exists() and read(error)["key"]==key, "Error ambiguo")
            results[name] = dict(valid=False,issues=["engine_error"])
            continue
        trace = read(stored)
        traces[name] = trace
        results[name] = check(cfg,key,trace,cfg["inputs"])
    control = keys[0]
    valid_control = results[control]["valid"]
    for k,item in results.items():
        if item["valid"] and valid_control and not same_output(traces[k],traces[control]):
            item["issues"].append("different_output")
            item["valid"] = False
    ranked = sorted((k for k in results if results[k]["valid"]),key=lambda k:results[k]["wall_ms"])
    alt = next((k for k in ranked if k!=control),None)
    return dict(runtime=runtime,hardware=identity(cfg["resources"][0]),source_digest=stamp([cfg,traces,results]),
                reference=control,results=results,fastest=ranked[0] if ranked else None,
                compare=alt if valid_control else None,default=control if valid_control else None,
                confirmed=False)


def frozen(root):
    result = audit(root)
    require(result["runtime"]["model"]==MODEL and result["compare"],"Falta una comparación válida")
    key = int(result["compare"])
    return dict(source_digest=result["source_digest"], runtime=result["runtime"],device=result["hardware"],
                keys=[key,"auto"],inputs=[20,21,22,23],minimum_gain=MARGIN)


def validate(screen, verification):
    lock = read(verification/"locked.json")
    require(lock==frozen(screen),"Ha cambiado la selección")
    cfg = read(screen/"config.json")
    alt,base = lock["keys"]
    a,b = [read(verification/f"{k}.json") for k in (alt,base)]
    sa,sb = [check(cfg,k,x,lock["inputs"]) for k,x in zip(lock["keys"],(a,b),strict=True)]
    verify_placement(cfg["info"],a["placement"],alt)
    verify_placement(cfg["info"],b["placement"],base)
    require(sa["valid"] and sb["valid"],"No se pudo completar la comprobación")
    same = same_output(a,b)
    pairs = [1-r["wall_ms"]/s["wall_ms"] for r,s in zip(a["rows"][1:],b["rows"][1:],strict=True)]
    original = audit(screen)["results"]
    previous = 1-original[str(alt)]["wall_ms"]/original[base]["wall_ms"]
    passed = (same and min(previous, median(pairs))>=MARGIN and all(g>0 for g in pairs)
              and sa["ttft_ms"]<=sb["ttft_ms"]*(1+MARGIN))
    return dict(alternative=alt,auto=sb,candidate=sa,outputs_match=same,
                gains_pct=[100*p for p in pairs],median_gain_pct=100*median(pairs),
                initial_gain_pct=100*previous,selected=alt if passed else base,
                use_for="Local short-prompt experiment only",confirmed=False)


def show(report):
    for k,r in report["results"].items():
        if not r.get("warm"):
            print(k,r["issues"])
            continue
        print(f"{k:11} | {r['median_tps']:.3f} t/s | primer token {r['ttft_ms']:.0f} ms | "
              f"total {r['wall_ms']:.0f} ms | libres {r['min_gpu_free']/GIB:.2f} GPU / "
              f"{r['min_ram_free']/GIB:.2f} RAM | {r['issues'] or 'OK'}")
    print("Menor tiempo total observado", report["fastest"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--verification",type=Path)
    args=p.parse_args()
    if args.verification:
        report=validate(args.folder,args.verification)
        print("Opción",report["selected"],"· diferencia mediana",round(report["median_gain_pct"],2),"%")
    else:
        report=audit(args.folder)
        show(report)
    if args.out:
        write(args.out,report)

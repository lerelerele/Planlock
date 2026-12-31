"""Audit E0.13 records offline. No torch import or execution of the recorded code."""
import json
import math
import statistics as stats
import sys
from pathlib import Path
from matrix import configuration, require, LABELS
from audit_memory import read, peaks, check_run
from planlock_memory import exceeds


def profile(rows, refs, cfg, key, rep, spec):
    fields="peak_allocated" if cfg["gpu"] else "peak_tracked"
    entries=[]
    require(len(rows)==len(refs)==2,"Missing rank")
    for rank,(r,ref) in enumerate(zip(rows,refs)):
        current=check_run(r,ref,cfg,key,rep,rank,spec)
        baseline=peaks(ref,cfg)
        over=exceeds(baseline,current,cfg["gpu"])
        entries.append(dict(rank=rank,rep=rep,**current,over=over))
    require(rows[0]["events"]==rows[1]["events"] and rows[0]["torch"]==rows[1]["torch"],"Peers disagree")
    durations=[max(pair) for pair in zip(*(r["ms"] for r in rows),strict=True)]
    return dict(records=entries,samples=durations,median_ms=stats.median(durations),
                peak=max(p[fields] for p in entries),increment=max(p["increment"] for p in entries),
                calls=len(rows[0]["events"]["fsdp"]),tp=len(rows[0]["events"]["tp"]))


def frontier(results):
    # Diagnostic only. No timing threshold or significance test is applied to a pilot.
    valid={k:r for k,r in results.items() if not r["overruns"] and k!="torch_match"}
    def dominates(a,b):
        return (a["median_ms"]<=b["median_ms"] and a["peak"]<=b["peak"]
                and (a["median_ms"]<b["median_ms"] or a["peak"]<b["peak"]))
    return sorted(k for k,r in valid.items() if not any(dominates(s,r) for s in valid.values()))


def contrasts(results):
    pairs=[
        ("move_retention","early","late"),
        ("recompute_only","base","replay"),
        ("recompute_with_retention","late","compact"),
        ("retain_with_recompute","replay","compact"),
        ("identical_policy_repeat","torch_match","compact"),
        ("light_vs_base","base","light"),
        ("compact_vs_base","base","compact"),
    ]
    table={}
    for label,control,test in pairs:
        a,b=results[control],results[test]
        table[label]=dict(reference=control,variant=test,peak_delta=b["peak"]-a["peak"],
                          step_delta_pct=100*(b["median_ms"]/a["median_ms"]-1),
                          fsdp_delta=b["fsdp_calls"]-a["fsdp_calls"],
                          per_round_step_delta_pct=[100*(v/u-1) for u,v in
                              zip(a["round_ms"],b["round_ms"],strict=True)])
    return table


def summarize(rows,policy,gpu):
    samples=[t for r in rows for t in r["samples"]]
    records=[p for r in rows for p in r["records"]]
    require(len({(r["calls"],r["tp"]) for r in rows})==1,"Unstable call count")
    return dict(fsdp_calls=rows[0]["calls"],tp_calls=rows[0]["tp"],
                retained=policy["retained_bytes"],saved_inputs=policy["saved_input_bytes"],
                recomputed=len(policy["recompute"]),
                peak=max(r["peak"] for r in rows),increment=max(r["increment"] for r in rows),
                reserve=max(p["peak_reserved"] for p in records) if gpu else None,
                startup=max(p["startup_allocated"] for p in records) if gpu else None,
                median_ms=stats.median(samples),round_ms=[r["median_ms"] for r in rows],
                steps=len(samples),overruns=[p for p in records if p["over"]])


def audit(root):
    root=Path(root)
    cfg=read(root/"config.json")
    spec=read(root/"plan.json")
    require(spec["world"]==2 and len(spec["plans"][0]["units"])==11,"Unexpected workload")
    rounds=len(cfg["orders"])
    require(configuration(spec,cfg["gpu"],cfg["sweep"],rounds,cfg["seed"])==cfg,"Matrix drift")
    selector=read(root/"selector.json")
    ns=selector["samples_ns"]
    require(len(ns)==50 and all(type(t) is int and t>0 for t in ns) and
            selector["median_us"]==stats.median(ns)/1000,"Selector timing")
    def load(rep,key):
        folder=root/f"{rep}-{key}"
        require(not (folder/"failure.json").exists(),f"Failed trial {folder.name}")
        return [read(folder/f"rank{r}.json") for r in range(2)]
    base=[load(i,"base") for i in range(rounds)]
    require(len({r[0]["outputs"][0]["digest"] for r in base})==rounds,"Repeated input round")
    for row in base:
        for i in range(2):
            require(all(row[i][key]==base[0][i][key] for key in ("init","device","torch")),"Round drift")
    results={}
    for key,policy in cfg["plans"].items():
        rows=[profile(load(i,key),base[i],cfg,key,i,spec) for i in range(rounds)]
        results[key]=summarize(rows,policy,cfg["gpu"])
    require(results["base"]["fsdp_calls"]==32,"Base FSDP mismatch")
    tail=["late"]+[f"tail_r{i}" for i in range(1,7)]+["compact"]
    passed=[i for i,k in enumerate(tail) if k in results and not results[k]["overruns"]
            and (k!="compact" or not results["torch_match"]["overruns"])]
    return dict(phase="E0.13",stage="exploratory",confirmed=False,rounds=rounds,
                gpu=cfg["gpu"],torch=base[0][0]["torch"],devices=[r["device"] for r in base[0]],
                parameters=base[0][0]["parameters"],reference="base",
                memory_metric="cuda_allocated" if cfg["gpu"] else "cpu_tracked",
                selector_us=selector["median_us"],results=results,contrasts=contrasts(results),
                tail_feasible_counts=passed,full_sweep=cfg["sweep"],
                min_tested_replay=min(passed,default=None),frontier=frontier(results))


def show(summary):
    print("E0.13 ·",summary["memory_metric"],"· exploración")
    for k,r in summary["results"].items():
        state="excede" if r["overruns"] else "cumple"
        print(f'{LABELS.get(k,k)} | {r["fsdp_calls"]} FSDP | pico {r["peak"]/2**20:.2f} MiB | '
              f'+{r["increment"]/2**20:.2f} MiB | {r["median_ms"]:.2f} ms | {state}')
    print("Bloques mínimos recalculados entre las opciones probadas al retener cinco al final",
          summary["min_tested_replay"] if summary["min_tested_replay"] is not None else "ninguna opción viable")
    print("Coste mediano de generar propuestas con el inventario listo",summary["selector_us"],"µs")
    print("La confirmación con sesiones independientes sigue pendiente.")


if __name__=="__main__":
    root=Path(sys.argv[1])
    summary=audit(root)
    if (root/"summary.json").exists():
        require(read(root/"summary.json")==summary,"Stored report altered")
    show(summary)

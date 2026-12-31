"""Reproduce the selection from two-rank JSON records, without importing torch."""
import json
import math
import re
import statistics
import sys
from pathlib import Path
from planlock_v4 import compare
from planlock_v5 import require
from planlock_memory import proposals, choose, exceeds


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def valid_hash(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def peaks(record,cfg):
    samples=record["memory"]
    gpu=cfg["gpu"]
    require(len(samples)==(cfg["steps"] if gpu else 2), "Missing peak samples")
    for s in samples:
        require(type(s["increment"]) is int and s["increment"]>0, "Invalid increment")
        if gpu:
            require(0<s["start_allocated"]<s["peak_allocated"]<=s["peak_reserved"] and
                    s["peak_allocated"]-s["start_allocated"]==s["increment"], "Invalid GPU counters")
        elif cfg.get("counter")=="storage":
            require(0<s["start_tracked"]<s["peak_tracked"] and
                    s["increment"]==s["peak_tracked"]-s["start_tracked"] and
                    0<s["end_delta"]<=s["increment"], "Invalid storage stats")
        else:
            require(s["records"]>0 and s["end_delta"]<=s["increment"],"Invalid CPU counters")
    p=dict(increment=max(s["increment"] for s in samples))
    if cfg.get("counter")=="storage":
        p.update(peak_tracked=max(s["peak_tracked"] for s in samples))
    if gpu:
        require(0<record["startup_allocated"]<=record["startup_reserved"], "Invalid startup")
        p.update(peak_allocated=max(s["peak_allocated"] for s in samples),
                 peak_reserved=max(s["peak_reserved"] for s in samples),
                 startup_allocated=record["startup_allocated"],startup_reserved=record["startup_reserved"])
    return p


def check_run(r, ref, cfg, key, rep, rank, spec):
    require((r["policy"],r["rep"],r["rank"])==(key,rep,rank),"Identity")
    require(r["backend"]==("nccl" if cfg["gpu"] else "gloo"),"Wrong backend")
    require(all(r[k]==ref[k] for k in ("torch","backend","device","parameters","init","outputs","checks")),
            f"Model or trajectory mismatch in {rep}/{key}/{rank}")
    require(valid_hash(r["init"]) and r["parameters"]>0,"Model")
    if cfg["width"]==512:
        require(r["parameters"]==28342016,"Model size")
    total=cfg["warm"]+1+cfg["steps"]
    require(len(r["outputs"])==total and all(math.isfinite(x["loss"]) and valid_hash(x["digest"])
                                            for x in r["outputs"]), "Outputs")
    require(set(r["checks"])=={"1",str(cfg["warm"]+1),str(total)}, "Missing state check")
    for c in r["checks"].values():
        require(set(c)=={"weights","gradients","exp_avg","exp_avg_sq"} and
                all(valid_hash(v) for v in c.values()), "AdamW state")
    require(len(r["ms"])==cfg["steps"]-(0 if cfg["gpu"] else 2) and
            all(math.isfinite(t) and t>0 for t in r["ms"]), "Timings")
    expected=[]
    policy=cfg["plans"][key]
    for unit in spec["plans"][rank]["units"]:
        events=unit["events"]
        expected.extend(events[1:] if unit["path"] in policy["keep"] else events)
    calls=r["events"]["fsdp"]
    require(compare(expected,calls)["match"],"Unexpected FSDP calls")
    require(r["events"]["tp"] and r["events"]["tp"]==ref["events"]["tp"],"TP drift")
    original=ref["events"]["fsdp"]
    require(len(original)-len(calls)==policy["saved_calls"] and
            sum(x["input_bytes"] for x in original)-sum(x["input_bytes"] for x in calls)==policy["saved_input_bytes"],
            "Prediction mismatch")
    return peaks(r,cfg)


def audit(out):
    cfg=read(out/"config.json")
    spec=read(out/"plan.json")
    orders=cfg["orders"]
    require(len(orders) in (1,2,4) and cfg["plans"]==proposals(spec), "Config")
    require(cfg["warm"]>=2 and cfg["steps"]>=3,"Step count")
    keys=set(orders[0])
    require({"base","compact","light"}<=keys<=set(cfg["plans"]), "Incomplete experiment")
    if cfg["gpu"]:
        require(cfg["width"]==512 and "legacy" not in keys,"GPU configuration")
    results={}
    for key in sorted(keys):
        data=[]
        over=[]
        times=[]
        for rep,order in enumerate(orders):
            require(set(order)==keys and len(order)==len(keys),"Unequal rounds")
            if rep%2:
                require(order==orders[rep-1][::-1], "Unbalanced order")
            rows=[]
            for rank in range(2):
                ref=read(out/f"{rep}-base"/f"rank{rank}.json")
                row=read(out/f"{rep}-{key}"/f"rank{rank}.json")
                p=check_run(row,ref,cfg,key,rep,rank,spec)
                violations=exceeds(peaks(ref,cfg),p,cfg["gpu"])
                if violations:
                    over.append(dict(rep=rep,rank=rank,fields=violations))
                data.append(dict(rep=rep,rank=rank,**p))
                rows.append(row)
            require(rows[0]["events"]==rows[1]["events"] and rows[0]["torch"]==rows[1]["torch"],"Peer mismatch")
            times.extend(max(pair) for pair in zip(rows[0]["ms"],rows[1]["ms"],strict=True))
        results[key]=dict(policy=cfg["plans"][key],max_increment=max(p["increment"] for p in data),
                          peaks=data,overruns=over,median_ms=statistics.median(times),
                          fsdp_calls=len(rows[0]["events"]["fsdp"]),tp_calls=len(rows[0]["events"]["tp"]))
    selected=choose(results)
    return dict(metric="CUDA_ALLOCATED" if cfg["gpu"] else ("CPU_TRACKED_STORAGE" if cfg.get("counter")=="storage" else "CPU_TENSOR_DELTA"),width=cfg["width"],
                parameters=rows[0]["parameters"],rounds=len(orders),selected=selected,
                selected_policy=cfg["plans"][selected],results=results)


if __name__=="__main__":
    root=Path(sys.argv[1])
    summary=audit(root)
    if (root/"summary.json").exists():
        require(read(root/"summary.json")==summary,"Summary drift")
    print(json.dumps(summary,indent=2))


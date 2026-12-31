"""Recompute paired statistics from the saved results."""
from statistics import median
from math import isfinite
from planlock_v5 import read,require


def report(root):
    cfg=read(root/"config.json")
    n=cfg["world"]
    keys=["single"] if n==1 else ["base","optimized"]
    out={}
    for kind in ("llama","deepseek"):
        records=[read(root/f"{kind}-{i}.json") for i in range(n)]
        require(all(len(r["rows"])==cfg["pairs"] and r["matched"]==(n==2) for r in records),"Incomplete records")
        times={k:[] for k in keys}
        result=dict(parameters=records[0]["parameters"])
        for j in range(cfg["pairs"]):
            rows=[r["rows"][j] for r in records]
            for row in rows:
                require(list(row)==(keys[::-1] if j%2 else keys),"Unexpected order")
                require(all(isfinite(v["ms"]) and v["ms"]>0 and isfinite(v["loss"]) for v in row.values()),"Invalid measurement")
            for k in keys:
                times[k].append(max(row[k]["ms"] for row in rows))
        for k in keys:
            result[k+"_median_ms"]=round(median(times[k]),3)
            result[k+"_global_tokens_per_second"]=round(128*n*1000/median(times[k]),2)
            if cfg["cuda"]:
                result[k+"_peak_allocated_bytes"]=max(row[k]["peak_allocated"] for r in records for row in r["rows"])
        if n==2:
            d=read(root/f"{kind}-decision.json")
            for rank in range(n):
                traces=[read(root/f"{kind}-{rank}-{k}.json") for k in keys]
                require(all(t["comparison"]["match"] for t in traces),"Unverified trace")
                x,y=[t["events"] for t in traces]
                require(cfg.get("manual",False) or len(x)-len(y)==d["saved_calls_per_rank"] and
                        sum(e["input_bytes"] for e in x)-sum(e["input_bytes"] for e in y)==d["saved_input_bytes_per_rank"],"Incorrect savings")
            gains=[100*(1-b/a) for a,b in zip(times["base"],times["optimized"])]
            result.update(paired_reduction_pct=round(median(gains),2),wins=sum(g>0 for g in gains),
                          pairs=len(gains),saved_calls_per_rank=len(x)-len(y),
                          saved_input_bytes_per_rank=sum(e["input_bytes"] for e in x)-sum(e["input_bytes"] for e in y))
        out[kind]=result
    return out


if __name__=="__main__":
    import sys,json
    from pathlib import Path
    print(json.dumps(report(Path(sys.argv[1])),indent=2))

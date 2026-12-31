"""Audit timing blocks and recorded warm-step inventories without PyTorch."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from planlock_v4 import compare
from planlock_v5 import bundle, read, require, validate
from planlock_v7 import optimize


def summarize(records):
    for record in records:
        require(all(record[k] is True for k in ("outputs_equal","weights_equal","gradients_equal")),"Numerical checks")
        require(len(record["rows"])==20,"Missing timing blocks")
        for i,row in enumerate(record["rows"]):
            require(list(row)==(["base","optimized"] if i%2==0 else ["optimized","base"]),"Run order")
            require(all(math.isfinite(x) and x>0 for x in row.values()),"Invalid timing")
    a,b=([max(r["rows"][i][k] for r in records) for i in range(20)] for k in ("base","optimized"))
    gain=[100*(1-y/x) for x,y in zip(a,b)]
    return dict(base_ms=round(median(a),3),optimized_ms=round(median(b),3),
                paired_reduction_pct=round(median(gain),2),wins=sum(g>0 for g in gain),
                base_first_pct=round(median(gain[::2]),2),optimized_first_pct=round(median(gain[1::2]),2))


def audit(root,n):
    folder=root/f"n{n}"
    require(read(folder/"params.json")["world"]==n,"Incorrect world")
    results={}
    for width in (256,512,1024):
        path=folder/str(width)
        d=read(path/"decision.json")
        sizes=[]
        for key in ("base","optimized"):
            plans=[read(path/f"{key}-{j}.json") for j in range(n)]
            b=bundle(plans,f"linear6-{width}")
            validate(b)
            if key=="base":
                require(optimize(b,12*width*(width+1))==d,"Decision mismatch")
            for j,plan in enumerate(plans):
                events=read(path/f"{key}-{j}-events.json")
                require(compare(plan["events"],events)["match"],"Measurement mismatch")
                if j==0:
                    sizes.append((len(events),sum(e["input_bytes"] for e in events)))
        require(sizes[0][0]-sizes[1][0]==d["saved_calls_per_rank"] and
                sizes[0][1]-sizes[1][1]==d["saved_input_bytes_per_rank"],"Savings mismatch")
        results[str(width)]=summarize([read(path/f"rank-{j}.json") for j in range(n)])
    return results


def audit_cuda(root):
    data=read(root/"cuda.json")
    for width in (256,512,1024):
        size=4*width*(width+1)
        d=read(root/"n2"/str(width)/"decision.json")
        for key in ("base","optimized"):
            retained=set(d["reshard_after_forward"]) if key=="optimized" else set()
            count=12-len(retained)
            peak=max(sum(str(j) in retained for j in range(i))+1 for i in range(6))
            require(data[str(width)][key]==dict(assemblies=count,device_copy_bytes=size*count,
                    peak_assembled_bytes=size*peak,retained_bytes=size*len(retained),
                    verified_buffers=12),"CUDA replay record mismatch")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--world",type=int,choices=(2,4))
    a=p.parse_args()
    if (a.root/"cuda.json").exists():
        audit_cuda(a.root)
    print(json.dumps({str(n):audit(a.root,n) for n in ([a.world] if a.world else [2,4])},indent=2))

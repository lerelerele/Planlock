"""Verify Kaggle paired results from the ZIP without importing PyTorch."""
import argparse
from collections import Counter
import json
from math import isclose,isfinite
from statistics import median
from zipfile import ZipFile
from planlock_v5 import require


def audit(filename):
    output=[]
    with ZipFile(filename) as z:
        require(z.testzip() is None,"Damaged ZIP")
        require(len(z.namelist())==len(set(z.namelist())),"Repeated archive member")
        for size in (500,1000):
            for ref in ("base","manual"):
                def read(name):
                    return json.loads(z.read(f"{size}-{ref}/{name}.json"))
                cfg=read("config")
                require(cfg["cuda"] and cfg["world"]==2 and len(cfg["gpus"])==2 and cfg["pairs"]==12
                        and cfg["target"]==size and cfg["manual"]==(ref=="manual"),"Unexpected configuration")
                for kind in ("llama","deepseek"):
                    name=f"{kind}-{size}-{ref}"
                    summary=read("summary")[kind]
                    d=read(kind+"-decision")
                    chosen=set(d["reshard_after_forward"])
                    manual=read("manual-"+kind) if ref=="manual" else dict(keep={},unused=d["budget_per_rank"])
                    keep=set(manual["keep"])
                    width,depth={("llama",500):(1664,15),("llama",1000):(1792,26),
                                 ("deepseek",500):(1920,13),("deepseek",1000):(2048,23)}[kind,size]
                    w=width
                    costs={f"layers.{j}":(48*w*w+8*w if kind=="llama" else
                              (47*w*w+9*w if j==0 else 41*w*w+25*w)) for j in range(depth)}
                    budget=sum(costs.values())//2
                    require(d["budget_per_rank"]==budget and sum(costs[t] for t in chosen)==d["additional_padded_bytes_per_rank"]<=budget,name)
                    require(sum(costs[t] for t in keep)==budget-manual["unused"]<=budget,name)
                    if ref=="manual":
                        require(keep==set(list(costs)[:depth//2]),"Unexpected manual selection")
                    ranks=[read(f"{kind}-{i}") for i in range(2)]
                    require(all(r["matched"] and len(r["rows"])==12 and r["parameters"]==summary["parameters"] for r in ranks),name)
                    keys=["base","optimized"]
                    traces=[]
                    for key in keys:
                        pair=[read(f"{kind}-{i}-{key}") for i in range(2)]
                        require(all(p["comparison"]["match"] for p in pair),name)
                        def bag(p):
                            return Counter((e["op"],tuple(e["ranks"]),e["input_bytes"],e["output_bytes"]) for e in p["events"])
                        require(bag(pair[0])==bag(pair[1]),"Peer mismatch")
                        retained=keep if key=="base" else chosen
                        expected=Counter()
                        for layer,num in dict(costs,root=4*2049*w).items():
                            expected["AG",(0,1),num//2,num]+=1 if layer=="root" or layer in retained else 2
                            expected["RS",(0,1),num,num//2]+=1
                        require(bag(pair[0])==expected,"Unexpected measured inventory")
                        traces.append(pair[0]["events"])
                    old,new=traces
                    saved=sum(e["input_bytes"] for e in old)-sum(e["input_bytes"] for e in new)
                    require(saved==summary["saved_input_bytes_per_rank"] and len(old)-len(new)==summary["saved_calls_per_rank"],name)
                    require(len(old)-len(new)==len(chosen)-len(keep) and 2*saved==d["additional_padded_bytes_per_rank"]-(d["budget_per_rank"]-manual["unused"]),name)
                    gains=[]
                    for i in range(12):
                        rows=[r["rows"][i] for r in ranks]
                        require(all(list(row)==(keys[::-1] if i%2 else keys) for row in rows),name)
                        for row in rows:
                            require(isclose(row["base"]["loss"],row["optimized"]["loss"],rel_tol=1e-5,abs_tol=1e-6),name)
                        a,b=[max(row[k]["ms"] for row in rows) for k in keys]
                        require(min(a,b)>0 and isfinite(a+b),name)
                        gains.append(100*(1-b/a))
                    med=round(median(gains),2)
                    wins=sum(x>0 for x in gains)
                    require(med==summary["paired_reduction_pct"] and wins==summary["wins"],name)
                    output.append(dict(case=name,median_pct=med,wins=wins,
                                       reference_first=round(median(gains[::2]),2),planlock_first=round(median(gains[1::2]),2),
                                       saved_calls=len(old)-len(new),saved_input=saved,same_selection=chosen==keep,
                                       extra_peak_MiB=round((summary["optimized_peak_allocated_bytes"]-summary["base_peak_allocated_bytes"])/2**20,1)))
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("zip")
    print(json.dumps(audit(p.parse_args().zip),indent=2))

"""Descriptive timing checks. This file never modifies the acceptance rule."""
from math import ceil
from statistics import median
from audit22 import read, reduction, require, verify, LIBRARY
from run21 import EXPERT


def summarize(rows_a,rows_b):
    by_task=[]
    for a,b in zip(rows_a,rows_b,strict=True):
        task=[]
        for x,y,counts in zip(a["events"],b["events"],a["steps"],strict=True):
            require(x["step"]==y["step"] and x["async"]+y["async"]==1,"Par de pasos inválido")
            task.append((y,x,counts[1]) if x["async"] else (x,y,counts[1]))
        by_task.append(task)
    def benefit(tasks):
        pairs=[x for q in tasks for x in q]
        return reduction(*(sum(p[k]["us"] for p in pairs) for k in (0,1)))
    omit_one=[benefit(by_task[:i]+by_task[i+1:]) for i in range(len(by_task))]
    pairs=[p for task in by_task for p in task]
    def distribution(k):
        series=[p[k] for p in pairs]
        times=sorted(e["us"] for e in series)
        worst=max(series,key=lambda e:e["us"])
        return dict(median_us=median(times),p95_us=times[ceil(.95*len(times))-1],
                    max_us=worst["us"],max_step=worst["step"],max_step_wait_us=worst["wait"],
                    wait_pct=100*sum(e["wait"] for e in series)/sum(times))
    return dict(steps=len(pairs),disk_misses=sum(p[2] for p in pairs),
                bytes=sum(p[2] for p in pairs)*EXPERT,stock=distribution(0),stream=distribution(1),
                per_query=[benefit([q]) for q in by_task],without_one=omit_one)


def timing(data,folder,library=LIBRARY):
    report=verify(data,folder,library=library)
    result=summarize(*(read(folder/(s+".json"))["rows"][1:] for s in ("abba","baab")))
    require(result["steps"]==report["cross"]["steps"],"Faltan pasos")
    return result


if __name__=="__main__":
    from pathlib import Path
    import argparse
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--library",default=LIBRARY,type=str.lower)
    args=parser.parse_args()
    print(json.dumps(timing(args.data,args.folder,args.library),indent=2))

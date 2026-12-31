"""Audit stored evidence offline. No distributed libraries are imported."""
import argparse
from collections import Counter
from planlock_v5 import read,compare,require,bundle,validate,Path
import json


def measured(plan,records):
    plans=[]
    for r in records:
        require(Counter(r["profiler"])==Counter(e["op"] for e in r["events"]),"profiler")
        plans.append(dict(schema=4,scope=plan["plans"][0]["scope"],events=r["events"],
                          units=[{"events":r["events"]}]))
    return bundle(plans,plan["workload"])


def audit(root):
    stats=Counter()
    for folder in sorted((root/"validation").iterdir()):
        if (folder/"params.json").exists():
            args=read(folder/"params.json")
            n=args["world"]
            captures=[read(folder/f"rank-{i}.json") for i in range(n)]
            runs=[([read(folder/f"{i}-{j}-prior.json") for j in range(n)],
                   [r[i] for r in captures]) for i in range(args["count"])]
        else:
            n=read(folder/"report.json")["world"]
            runs=[([read(folder/f"prior-{i}.json") for i in range(n)],
                   [read(folder/f"observed-{i}.json") for i in range(n)])]
        for plans,records in runs:
            b=bundle(plans,folder.name)
            require(compare(b,measured(b,records))["decision"]=="PASS","control failed")
            stats["previous_pass"]+=1
    for folder in sorted((root/"pairs").iterdir()):
        args=read(folder/"params.json")
        n=args["world"]
        for i in range(args["count"]):
            p=folder/str(i)
            plans=[]
            traces=[]
            for name in ("retain","reshard"):
                plan=read(p/f"{name}.json")
                plans.append(plan)
                captures=[read(p/f"{name}-{j}-observed.json") for j in range(n)]
                trace=measured(plan,captures)
                traces.append(trace)
                require(compare(plan,trace)["decision"]=="PASS","unexpected measurement")
                stats["events"]+=sum(len(r["events"]) for r in captures)
            for j in range(n):
                require(read(p/f"numeric-{j}.json")==dict(output_equal=True,grad_equal=True),"numerics")
            decision=read(p/"decision.json")
            for change in decision["changes"]:
                for key in ("added","removed"):
                    change[key].sort()
            require(compare(*plans)==decision==compare(*traces),"decision mismatch")
            require(decision["decision"]=="REGRESSION","missing signal")
            require(all(c["op"]=="AG" and c["delta"]["calls"]>0 for c in decision["changes"]),"unexpected cause")
            require(compare(*reversed(plans))["decision"]=="REVIEW","reverse check")
            stats["paired_regressions"]+=1
            stats["rank_pairs"]+=n
            for r in decision["per_rank"]:
                stats["additional_calls"]+=r["after"]["calls"]-r["before"]["calls"]
                stats["additional_input_bytes"]+=r["after"]["input_bytes"]-r["before"]["input_bytes"]
    require(stats["previous_pass"] and stats["paired_regressions"],"empty evidence")
    return dict(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))

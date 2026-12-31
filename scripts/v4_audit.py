"""Audit preflight predictions against recorded collectives. No torch import required."""
import argparse,json
from collections import Counter
from pathlib import Path
from planlock_v4 import compare,summary

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def check(plan,measurement,rank):
    events=measurement["events"]
    if not events or any(rank not in row["ranks"] for row in events):
        raise ValueError("invalid rank membership")
    if Counter(measurement["profiler"])!=Counter(e["op"] for e in events):
        raise ValueError("profiler mismatch")
    if not compare(plan["events"],events)["match"]:
        raise ValueError("operation, group, multiplicity or size mismatch")
    if plan["events"]!=[e for unit in plan["units"] for e in unit["events"]]:
        raise ValueError("inconsistent units")
    return events

def audit(root):
    results={}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        observed=[]
        if (folder/"params.json").exists():
            args=read(folder/"params.json")
            n=args["world"]
            count=args["count"]
            if len(read(folder/"cases.json"))!=count:
                raise ValueError("case count")
            for rank in range(n):
                rows=read(folder/f"rank-{rank}.json")
                if len(rows)!=count:
                    raise ValueError("missing cases")
                for i,row in enumerate(rows):
                    if (row["case"],row["rank"])!=(i,rank):
                        raise ValueError("row mismatch")
                    observed.extend(check(read(folder/f"{i}-{rank}-prior.json"),row,rank))
        elif (folder/"report.json").exists():
            report=read(folder/"report.json")
            n=report["world"]
            count=1
            if not report["numerical_checks"]:
                raise ValueError("numeric checks unavailable")
            for rank in range(n):
                obs=read(folder/f"observed-{rank}.json")
                observed.extend(check(read(folder/f"prior-{rank}.json"),obs,rank))
        else:
            raise ValueError("unknown run "+folder.name)
        results[folder.name]=dict(cases=count,ranks=n,events=len(observed),**summary(observed))
    if not results:
        raise ValueError("empty")
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    print(json.dumps(audit(p.parse_args().folder),indent=2))

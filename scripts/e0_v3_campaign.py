"""Reproducible v3 comparisons. Supply a pinned TorchTitan checkout for the dispatcher probes."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import e0_mutations as m
import e0_dispatch_probe as dispatcher
from e0_explicit import analyze, compare
from e0_extra_cases import cases


def campaign(out):
    stats = {}
    seen = set()
    with (out/"comparison.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["id","batch","equivalence","mutation","expected","v2","v3","reason"])
        def log(i,batch,eq,ch,want,v2,left,right):
            got=compare(left,right)
            stats.setdefault(batch,Counter())[want+" -> "+got]+=1
            writer.writerow([i,batch,eq,ch,want,v2,got,left.get("reason") or right.get("reason")])
        for i,g,s,k,eq,ch in m.plans():
            codes=[m.render(g,s,k,a,b) for a,b in [("", ""),(eq,""),("",ch),(eq,ch)]]
            traces=list(map(m.oracle,codes))
            if not (traces[0]==traces[1] and traces[2]==traces[3] and traces[0]!=traces[2]):
                raise ValueError(f"invalid oracle {i}")
            seen.add(repr(traces[0]))
            v2=list(map(m.inspect_source,codes))
            v3=list(map(analyze,codes))
            for batch,l,r in [("eq",0,1),("change",0,2),("mixed",1,3)]:
                old=m.compare(v2[l],v2[r],1,batch!="eq")
                log(i,batch,eq if r!=2 else "",ch if r!=1 else "",
                    "stable" if r==1 else "detected",old,v3[l],v3[r])
        for i,(name,want,a,b) in enumerate(cases()):
            log(i,"extra","",name,want,"",analyze(a),analyze(b))
    return dict(seed=m.SEED,distinct_traces=len(seen),batches=stats)


def dispatch_checks(root):
    # Reuse v2's exact source mutations, substituting only the measurement function.
    previous=dispatcher.measure
    def measure(tree):
        old=previous(tree)
        old["logical"]={fn: analyze(tree,fn) for fn in m.FUN}
        return old
    report=dispatcher.probe(root,measure=measure)
    base=report["baseline"]["logical"]
    for row in report["cases"]:
        row["v3"]={fn:compare(base[fn],row["logical"][fn]) for fn in m.FUN}
        row["pass"]=all(result==("detected" if fn==row["fn"] else "stable")
                        for fn,result in row["v3"].items())
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--titan",type=Path)
    args=p.parse_args()
    args.out=m.e.external_output(args.out)
    args.out.mkdir(parents=True,exist_ok=False)
    summary=campaign(args.out)
    if args.titan:
        d=dispatch_checks(args.titan)
        summary["dispatch_pass"]=sum(row["pass"] for row in d["cases"])
        (args.out/"dispatcher_v3.json").write_text(json.dumps(d,indent=2),encoding="utf8")
    print(summary)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")

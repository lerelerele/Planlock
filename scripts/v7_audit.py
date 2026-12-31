"""Audit measured collectives, post-forward parameters and optimality offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
from planlock_v5 import read, compare, require
from planlock_v7 import optimize
from v5_audit import measured


def exhaustive(units,budget):
    require(len(units)<=16,"Brute force only for small test models")
    best=(0,0,0)
    for mask in range(1<<len(units)):
        chosen=[u["events"][0] for j,u in enumerate(units) if mask & (1<<j)]
        cost=sum(e["output_bytes"] for e in chosen)
        if cost<=budget:
            best=max(best,(sum(e["input_bytes"] for e in chosen),len(chosen),-cost))
    return best


def audit(root):
    stats=Counter()
    for n in (2,4):
        folder=root/"v7"/f"n{n}"
        cases=read(folder/"cases.json")
        require(len(cases)==12,"Case count")
        for i,spec in enumerate(cases):
            path=folder/str(i)
            plan=read(path/"base.json")
            units=plan["plans"][0]["units"]
            require(all(u["reshard"] for u in units),"Expected all sharded")
            total=sum(u["events"][0]["output_bytes"] for u in units)
            budget=total*(1+i%3)//4
            d=read(path/"decision.json")
            require(d==optimize(plan,budget),"Decision mismatch")
            require(exhaustive(units,budget)==(d["saved_input_bytes_per_rank"],d["saved_calls_per_rank"],
                    -d["additional_padded_bytes_per_rank"]),"Non-optimal")
            traces=[]
            for name in ("base","candidate"):
                prior=read(path/f"{name}.json")
                require(prior["world"]==n and prior["plans"]==[read(path/f"{name}-{j}.json") for j in range(n)],"Prior")
                records=[read(path/f"{name}-{j}-observed.json") for j in range(n)]
                trace=measured(prior,records)
                require(compare(prior,trace)["decision"]=="PASS","Unexpected collectives")
                traces.append(trace)
                keys=d["reshard_after_forward"] if name=="candidate" else {}
                w=spec["widths"]
                size={"float32":4,"float64":8}[spec["precision"]]
                expected={k:(w[int(k)]+int(spec["bias"]))*w[int(k)+1]*size for k in keys}
                require(sum(expected.values())<=d["additional_padded_bytes_per_rank"]<=budget,"Allowance")
                for record in records:
                    require(record["retained"]==expected,f"Retention mismatch {path} {record['retained']} vs {expected}")
                    stats[name+"_calls"]+=len(record["events"])
                    stats[name+"_input_bytes"]+=sum(e["input_bytes"] for e in record["events"])
            for j in range(n):
                require(read(path/f"numeric-{j}.json")==dict(output_equal=True,grad_equal=True),"Numerics")
            for rank in compare(*traces)["per_rank"]:
                for key in ("calls","input_bytes"):
                    require(rank["before"][key]-rank["after"][key]==d["saved_"+key+"_per_rank"],"Savings mismatch")
            stats["improved"]+=int(bool(keys))
            stats["pairs"]+=1
            stats["rank_pairs"]+=n
    return dict(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))

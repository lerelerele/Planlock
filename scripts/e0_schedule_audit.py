"""Audit native pipeline evidence without torch, keeping both controls separate."""
import argparse,json,math
from pathlib import Path
from e0_map import digest,read,MANIFEST,REFERENCE_SHA
from planlock_v5 import require


def verify(rows,pe,seed):
    manifest=read(MANIFEST)
    config=manifest["pes"][pe]["overrides"]
    parts=config["module_fqns_per_model_part"]
    for rank,row in enumerate(rows):
        require(row["rank"]==rank and row["pe"]==pe and row["seed"]==seed and
                row["manifest"]==digest(manifest) and row["reference"]==REFERENCE_SHA,"identity")
        require(row["parts"]==parts and row["schedule"]==config["pipeline_parallel_schedule"],"schedule")
        require(set(row["runs"])=={"2","4","8"} and row["torch"]==rows[0]["torch"] and
                math.isfinite(row["baseline"]) and row["baseline"]==rows[0]["baseline"],"baseline")
    result=[]
    previous=None
    for count in (2,4,8):
        a,b=[row["runs"][str(count)] for row in rows]
        keys=set()
        routers={}
        outside=0
        for rank,r in enumerate([a,b]):
            balance={i:0 for i in range(rank,len(parts),2)}
            seen=balance.copy()
            for op,i in r["trace"]:
                require(i in balance and op in ("F","B"),"stage")
                balance[i]+=1 if op=="F" else -1
                seen[i]+=int(op=="F")
                require(0<=balance[i] and seen[i]<=count,"execution order")
            require(all(v==count for v in seen.values()) and not any(balance.values()),"trace count")
            require(r["serial_vs_full"]==b["scheduled_vs_full"] and r["top1_changed"]==b["top1_changed"],"output")
            require(r["grad_vs_full"]==r["serial_grad_vs_full"] and
                    set(r["grad_errors"])==set(r["grad_vs_full"]),"gradient control")
            for n,err in r["grad_errors"].items():
                require(n not in keys and any(n.startswith(p+".") for i in balance for p in parts[i]),"ownership")
                require(err==0,"microbatch gradient disagreement")
                keys.add(n)
                outside+=r["grad_vs_full"][n]["outside"]
            require(not set(routers).intersection(r["router"]),"duplicate routers")
            routers.update(r["router"])
        require(len(keys)==(45 if pe=="PE_dense" else 83) and (previous is None or keys==previous),"missing tensor")
        previous=keys
        require(set(routers)==({f"layers.{i}.moe.router" for i in range(1,6)} if pe=="PE_moe" else set()),"routing")
        require(b["output_error"]==0 and 0<=b["loss_error"]<=2e-6+2e-5*abs(rows[1]["baseline"]),"numerical check")
        result.append(dict(pe=pe,seed=seed,microbatches=count,tensors=len(keys),
            scheduled_vs_serial_max=0,vs_full=b["scheduled_vs_full"],grad_outside=outside,
            expert_changes=sum(routers.values()),top1_changes=b["top1_changed"],loss_error=b["loss_error"]))
    return result


def audit(root):
    records=[]
    for pe in ("PE_dense","PE_moe"):
        for seed in (741,742):
            rows=[read(root/f"{pe}-{seed}-{i}.json") for i in range(2)]
            records.extend(verify(rows,pe,seed))
    return dict(status="NATIVE_PP_ONLY",e0_closed=False,e6_computed=False,records=records)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    print(json.dumps(audit(p.parse_args().folder),indent=2))

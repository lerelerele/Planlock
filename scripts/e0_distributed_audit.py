"""Audit only the reduced CPU evidence. No dependency on PyTorch."""
from pathlib import Path
import json,argparse
from e0_map import digest,read,MANIFEST,REFERENCE_SHA
from planlock_v5 import require


def verify_bridge(ranks):
    require(len(ranks)==8,"Missing rank")
    totals={}
    for case in ("balanced","skew","empty"):
        sizes=[]
        for i,r in enumerate(ranks):
            pair=[i//2*2,i//2*2+1]
            shard=[i//4*4+i%2,i//4*4+i%2+2]
            require(r["groups"]==dict(ep=pair,tp=pair,fsdp=shard,efsdp=shard,pp=[i%4,i%4+4]),"Logical mesh")
            item=r["cases"][case]
            require(item["grad_error"]==item["output_error"]==0,"Reference mismatch")
            require(item["received"]==[ranks[k]["cases"][case]["sent"][i%2] for k in pair],"Splits")
            expected=[0]*8
            for src in pair:
                own=[0]*8
                for token in range(16):
                    for pick in range(3):
                        limit=4 if case=="empty" or (case=="skew" and token<13) else 8
                        index=(token+pick+src%2+i//4)%limit
                        own[index]+=1
                        expected[index]+=1
                require(ranks[src]["cases"][case]["sent"]==[sum(own[:4]),sum(own[4:])],"Sent")
            require(item["counts"]==expected[4*(i%2):4*(i%2)+4],"Expert counts")
            sizes.append(sum(item["counts"]))
        totals[case]=dict(assignments=sum(sizes),min_received=min(sizes),max_received=max(sizes))
    return totals


def verify_dense(rows):
    require(len(rows)==8,"Incomplete slice")
    for i,r in enumerate(rows):
        require(r["groups"]==dict(cp=[i//2*2,i//2*2+1],dp_replicate=[i%4,4+i%4],
                                   fsdp=list(range(i//4*4,i//4*4+4))),"Dense mesh")
        require(r["events"]==["c10d::_allgather_base_"]*2+["c10d::_reduce_scatter_base_","c10d::allreduce_"],"HSDP trace")
        require(r["cp_gather"] and r["norms"]==13 and 0<=r["grad_error"]<1e-5 and r["output_error"]==0,"Dense reference")
    return dict(max_grad_error=max(r["grad_error"] for r in rows),norms=13,calls_per_rank=4)


def verify_pp(rows,parts):
    paths=set()
    for i,r in enumerate(rows):
        expect=[["send" if a%2==i else "receive",a,b] for a,b in [(0,1),(1,2),(2,3),(3,2),(2,1),(1,0)]]
        require(r["events"]==expect and r["parts"]==parts,"PP trace")
        require(r["tensors"]==45 and r["grad_errors"] and not paths.intersection(r["grad_errors"]),"Gradient ownership")
        for path,error in r["grad_errors"].items():
            require(any(path.startswith(p+".") for stage in parts[i::2] for p in stage),"Wrong stage")
            require(0<=error<1e-5,"Gradient")
            paths.add(path)
    require(len(paths)==45 and rows[1]["output_error"]==0,"Incomplete model")
    return dict(tensors=len(paths),edges=3,max_grad_error=max(max(r["grad_errors"].values()) for r in rows))


def audit(root):
    manifest=read(MANIFEST)
    def load(folder,n):
        rows=[read(root/folder/f"rank{i}.json") for i in range(n)]
        for i,r in enumerate(rows):
            require(r["reference"]==REFERENCE_SHA and r["manifest"]==digest(manifest)
                    and r["rank"]==i and r["backend"]=="gloo" and r["torch"]==rows[0]["torch"],"Source")
        return rows
    return dict(status="CPU_COMPONENTS_ONLY",e0_closed=False,e6_computed=False,population_touched=False,
                moe=verify_bridge(load("bridge1",8)),dense=verify_dense(load("dense1",8)),
                pipeline=verify_pp(load("pp1",2),manifest["pes"]["PE_dense"]["overrides"]["module_fqns_per_model_part"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))

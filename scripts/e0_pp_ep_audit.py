"""CPU PP + EP evidence audit. No cluster or torch required."""
import argparse,json
from pathlib import Path
from e0_map import digest,read,MANIFEST,REFERENCE_SHA
from planlock_v5 import require


def audit(rows):
    require(len(rows)==8,"Missing rank")
    manifest=read(MANIFEST)
    parts=manifest["pes"]["PE_moe"]["overrides"]["module_fqns_per_model_part"]
    ops=["_token_count_exchange","_dispatch_token_exchange","_combine_token_exchange"]
    total=outside=top=0
    maximum=peak=0.
    for i,r in enumerate(rows):
        stage=i//4
        require((r["rank"],r["stage"],r["owner"],r["replica"])==(i,stage,i%2,i//2%2),"mesh")
        require(r["parts"]==parts and r["reference"]==REFERENCE_SHA and r["manifest"]==digest(manifest)
                and r["torch"]==rows[0]["torch"],"source")
        require(r["trace"]==list("FBFBFBFB" if stage else "FFBFBFBB"),"1F1B trace")
        keys={f"layers.{j}.moe.router" for j in ([3,4,5] if stage else [1,2])}
        for field in ("loads","expected_loads","calls","changes"):
            require(set(r[field])==keys,"router coverage")
        for key in keys:
            require(r["changes"][key]==0 and r["calls"][key]==ops*4,"routing or order")
            expected=r["expected_loads"][key]
            require(len(expected)==4 and expected==rows[i^1]["expected_loads"][key],"expert reference")
            for v in expected:
                require(len(v)==8 and sum(v)==192 and all(type(n)==int and 0<=n<=64 for n in v),"histogram")
            require(r["loads"][key]==[v[4*(i%2):4*(i%2)+4] for v in expected],"expert shard")
            total+=sum(map(sum,r["loads"][key]))
        require(len(r["grads"])==(44 if stage else 39) and set(r["grads"])==set(rows[stage*4]["grads"]),"parameters")
        for path,err in r["grads"].items():
            require(any(path.startswith(p+".") for p in parts[stage]),"ownership")
            require(err["outside"]==0 and 0<=err["max_abs"]<1e-5,"gradients")
            maximum=max(maximum,err["max_abs"])
        if stage:
            require(r["distributed_vs_local"]==dict(max_abs=0.,outside=0),"matched control")
            require(r["local_vs_joint"]==r["output"] and 0<=r["output"]["outside"]<=262144
                    and 0<=r["output"]["max_abs"]<1 and 0<=r["top1"]<=128,"joint control")
            peak=max(peak,r["output"]["max_abs"])
            outside+=r["output"]["outside"]
            top+=r["top1"]
    require(total==7680,"assignments")
    return dict(status="CPU_PP_EP_ONLY",e0_closed=False,e6_computed=False,assignments=total,
                microbatches=4,ranks=8,independent_replicas=2,expert_changes=0,
                max_grad_error_vs_joint=maximum,grad_outside=0,parameters=83,
                logits=1048576,matched_max_error=0,joint_max_error=peak,joint_outside=outside,
                top1_changes=top)


def load(root):
    return [read(root/f"rank{i}.json") for i in range(8)]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    print(json.dumps(audit(load(p.parse_args().folder)),indent=2))

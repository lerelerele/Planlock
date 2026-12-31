"""Audit numeric summaries, tensor identities and continuity across AdamW steps."""
from pathlib import Path
import argparse,json,math,re
from e0_map import digest,read,MANIFEST,REFERENCE_SHA
from planlock_v5 import require


def load(folder):
    return [read(folder/f"rank{i}.json") for i in range(8)]


def audit(rows,attention=False,vocab=False):
    require(len(rows)==8,"Missing rank")
    manifest=read(MANIFEST)
    parts=manifest["pes"]["PE_moe"]["overrides"]["module_fqns_per_model_part"]
    for i,r in enumerate(rows):
        require((r["rank"],r["stage"],r["owner"],r["replica"])==(i,i//4,i%2,i//2%2),"mesh")
        require(r["members"]==sorted([i,i^2]),"shard members")
        require(r["reference_numel"]==2*r["owned_numel"]>0 and
                rows[4*(i//4)]["owned_numel"]==r["owned_numel"],"shard size")
        require(r["tp_members"]==sorted([i,i^1]),"TP membership")
        expected={}
        if vocab:
            expected["lm_head.weight" if i>=4 else "tok_embeddings.weight"]=0
            require(r["owned_numel"]==[4091392,4387456][i//4],"vocab size")
        for layer in range(3*(i//4),3*(i//4+1)):
            prefix="layers."+str(layer)+"."
            branch=prefix+("moe.shared_experts." if layer else "feed_forward.")
            for key in ["w1","w2","w3"]:
                expected[branch+key+".weight"]=1 if key=="w2" else 0
            if attention:
                for key in ["wq","wkv_b","wo"]:
                    expected[prefix+"attention."+key+".weight"]=1 if key=="wo" else 0
        require(set(r["placements"])==set(expected),"TP coverage")
        for path,dim in expected.items():
            placement=["S(0)","S(1)"] if dim else ["_S(0, 2)","S(0)"]
            require(r["placements"][path]==placement,"TP placement")
        require(r["parts"]==parts and r["reference"]==REFERENCE_SHA and r["manifest"]==digest(manifest)
                and r["torch"]==rows[0]["torch"] and r["backend"]=="gloo","source")
        require(r["fused"] is True and r["optimizer"]=="AdamW" and
                r["options"]==dict(lr=.0001,betas=[.9,.999],eps=1e-8,weight_decay=.01),"optimizer")
        require(set(r["runs"])=={"1","2","3"},"incomplete training")
    stats=[]
    for step in (1,2,3):
        records=[r["runs"][str(step)] for r in rows]
        errors=[]
        assignments=0
        for i,r in enumerate(records):
            stage=i//4
            require((0<=r["output_error"]<2e-6) if stage else r["output_error"] is None,"outputs")
            require(r["trace"]==list("FBFBFBFB" if stage else "FFBFBFBB"),"schedule")
            require((math.isfinite(r["loss"]) and r["loss"]>0) if stage else r["loss"] is None,"loss")
            paths={f"layers.{j}.moe.router" for j in ([3,4,5] if stage else [1,2])}
            require(set(r["loads"])==set(r["calls"])==paths,"routes")
            for path in paths:
                require(r["calls"][path]==["_token_count_exchange","_dispatch_token_exchange","_combine_token_exchange"]*4,"dispatch")
                require(len(r["loads"][path])==4,"microbatches")
                for m,counts in enumerate(r["loads"][path]):
                    require(len(counts)==4 and all(type(v)==int and 0<=v<=64 for v in counts),"load")
                    require(sum(counts)+sum(records[i^1]["loads"][path][m])==192,"tokens")
                    assignments+=sum(counts)
            require(0<=r["sync_error"]<2e-6,"sync error")
            require((0<=r["full_grad_error"]<2e-6) if step==1 else r["full_grad_error"] is None,"reference")
            require(set(r["control_error"])=={"weight","exp_avg","exp_avg_sq"},"control")
            for err in r["control_error"].values():
                require(0<=err<2e-6,"AdamW disagreement")
                errors.append(err)
            params=r["params"]
            require(len(params)==(44 if stage else 39) and set(params)==set(records[4*stage]["params"]),"coverage")
            for n,p in params.items():
                require(any(n.startswith(path+".") for path in parts[stage]),"ownership")
                require(set(p)=={"before","weight","grad","exp_avg","exp_avg_sq"} and
                        all(re.fullmatch("[0-9a-f]{64}",v) for v in p.values()),"tensor fingerprints")
                require(p["before"]!=p["weight"],"unchanged tensor")
                if n in rows[i]["placements"]:
                    require(p["weight"]!=records[i^1]["params"][n]["weight"],"duplicated TP weights")
                elif ".inner_experts." not in n:
                    require(p==records[i^1]["params"][n],"shared tensor divergence")
                if step>1:
                    require(p["before"]==rows[i]["runs"][str(step-1)]["params"][n]["weight"],"step discontinuity")
        require(assignments==7680,"assignments")
        stats.append(dict(step=step,mean_loss=sum(r["loss"] for r in records[4:])/4,
                          assignments=assignments,max_reduction_error=max(r["sync_error"] for r in records),
                          max_optimizer_error=max(errors),max_logit_error=max(r["output_error"] for r in records[4:])))
    dense=[r["runs"]["1"]["without_tp"] for r in rows[4:]]
    require(all(math.isfinite(x["max_abs"]) and 0<=x["outside"]<=262144 and 0<=x["top1"]<=128 for x in dense),"baseline")
    return dict(status="CPU_PP_EP_FSDP_TP_ADAMW",attention=attention,
                TP_matrices=sum(len(rows[i]["placements"]) for i in (0,4)),
                no_tp_max=max(x["max_abs"] for x in dense),no_tp_outside=sum(x["outside"] for x in dense),
                top1_changes=sum(x["top1"] for x in dense),local_elements=[r["owned_numel"] for r in rows],ranks=8,logical_tensors=83,steps=stats,
                first_step_full_grad_error=max(r["runs"]["1"]["full_grad_error"] for r in rows),
                e0_closed=False,e6_computed=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--attention",action="store_true")
    a=p.parse_args()
    print(json.dumps(audit(load(a.folder),a.attention),indent=2))



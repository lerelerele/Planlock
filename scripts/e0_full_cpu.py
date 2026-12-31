"""Reduced full-depth CPU test. Separate from frozen PE validation."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import timedelta
from e0_reference_extractor import REFERENCE_SHA,external_output


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


def worker(rank,root,titan,case,world,retain):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.profiler import profile,ProfilerActivity
    sys.path.insert(0,str(titan))
    from torchtitan.models.common.attention import ScaledDotProductAttention
    if case=="llama":
        from torchtitan.models.llama3 import model_registry
    else:
        from torchtitan.models.deepseek_v3 import model_registry
    torch.set_num_threads(1)
    def build():
        torch.manual_seed(42)
        model=model_registry("debugmodel",attn_backend="flex").model.build()
        model.init_states(buffer_device=torch.device("cpu"))
        if len(model.layers)!=6:
            raise ValueError("unexpected layer count")
        for layer in model.layers.values():
            layer.attention.inner_attention=ScaledDotProductAttention(None)
        return model.train()
    def example(j):
        data=torch.randint(0,2048,(1,17),generator=torch.Generator().manual_seed(740+j))
        return data[:,:-1],data[:,1:]
    def forward(net,j):
        x,y=example(j)
        logits=net(x,positions=torch.arange(16)[None,:],attention_masks=None)
        return logits,torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten())
    dist.init_process_group("gloo",init_method=(root/"rendezvous").as_uri(),
                            rank=rank,world_size=world,timeout=timedelta(seconds=150))
    try:
        if world==2:
            mesh=init_device_mesh("cpu",(2,),mesh_dim_names=("fsdp",))
        else:
            mesh=init_device_mesh("cpu",(2,2),mesh_dim_names=("dp_replicate","fsdp"))
        ref=build()
        total=sum(p.numel() for p in ref.parameters())
        for j in range(world):
            output,loss=forward(ref,j)
            if j==rank:
                target=output.detach()
            (loss/world).backward()
        torch.optim.SGD(ref.parameters(),lr=0.01).step()
        model=build()
        for layer in model.layers.values():
            fully_shard(layer,mesh=mesh,reshard_after_forward=not retain)
        fully_shard(model,mesh=mesh,reshard_after_forward=not retain)
        opt=torch.optim.SGD(model.parameters(),lr=0.01)
        dist.barrier()
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            logits,loss=forward(model,rank)
            loss.backward()
            opt.step()
        events=[x.key for x in sorted(prof.events(),key=lambda x:x.time_range.start)
                if x.key.startswith("c10d::")]
        torch.testing.assert_close(logits,target,rtol=2e-5,atol=2e-6)
        diffs=dict(logits=(logits.detach()-target).abs().max().item(),grad=0.,weight=0.)
        count=0
        for (n,p),(m,q) in zip(model.named_parameters(),ref.named_parameters(),strict=True):
            if n!=m or p.grad is None or q.grad is None:
                raise ValueError(f"parameter mismatch or no gradient: {n} {m}")
            for key,l,r in [("grad",p.grad,q.grad),("weight",p,q)]:
                a=l.detach().to_local()
                b=r.detach().chunk(2,dim=0)[rank%2]
                torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
                diffs[key]=max(diffs[key],(a-b).abs().max().item())
            count+=1
        routes=[layer.moe.tokens_per_expert_E.detach().tolist()
                for layer in model.layers.values() if getattr(layer,"moe",None) is not None]
        if case=="deepseek" and (len(routes)!=5 or any(sum(row)!=16*3 for row in routes)):
            raise ValueError(f"routing mismatch {routes}")
        save(root/f"rank-{rank}.json",dict(rank=rank,events=events,max_errors=diffs,loss=loss.item(),
            parameters=total,parameter_tensors=count,expert_assignments=routes,torch=torch.__version__))
    finally:
        dist.destroy_process_group()


def run(root,titan,case,world,retain):
    import torch.multiprocessing as mp
    def git(*args):
        return subprocess.check_output(["git","-C",str(titan),*args],text=True).strip()
    if git("rev-parse","HEAD")!=REFERENCE_SHA or git("status","--porcelain"):
        raise ValueError("Require clean pinned checkout")
    root.mkdir(exist_ok=False,parents=True)
    # One unit per layer plus root. Resharding requires gather in each direction.
    manifest=json.loads((Path(__file__).resolve().parents[1]/"e0-manifest-candidate.json").read_text(encoding="utf8"))
    pe=manifest["pes"]["PE_dense" if case=="llama" else "PE_moe"]
    groups=pe["arquitectura"]["layers"]+1
    ag="c10d::_allgather_base_"
    rs="c10d::_reduce_scatter_base_"
    ar="c10d::allreduce_"
    predicted=[ag]*((1 if retain else 2)*groups)+([rs]+([ar] if world==4 else []))*groups
    plan=dict(case=case,world=world,reference_sha=REFERENCE_SHA,units=groups,training_steps=1,
              attention="causal SDPA",optimizer="SGD",dtype="float32",backend="gloo",
              reshard_after_forward=not retain,
              expected_counts={op:predicted.count(op) for op in (ag,rs,ar)},e0_closed=False,
              population_touched=False,scope="reduced CPU topology, no TP/EP/PP/CP")
    save(root/"prior.json",plan)
    mp.spawn(worker,args=(root,titan,case,world,retain),nprocs=world,join=True)
    from collections import Counter
    rows=[json.loads((root/f"rank-{i}.json").read_text()) for i in range(world)]
    report=dict(**plan,torch=rows[0]["torch"],parameters=rows[0]["parameters"],
                tensors=rows[0]["parameter_tensors"],numerical_checks=True,
                observed_counts=[dict(Counter(r["events"])) for r in rows],
                count_match=all(Counter(r["events"])==Counter(predicted) for r in rows),
                max_errors={k:max(r["max_errors"][k] for r in rows) for k in rows[0]["max_errors"]})
    save(root/"report.json",report)
    print(report)


if __name__=="__main__":
    os.environ["TORCH_COMPILE_DISABLE"]="1"
    os.environ["HF_HUB_OFFLINE"]="1"
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--titan",type=Path,required=True)
    p.add_argument("--case",choices=["llama","deepseek"],required=True)
    p.add_argument("--world",type=int,choices=[2,4],default=2)
    p.add_argument("--retain",action="store_true",help="Keep gathered parameters until backward")
    a=p.parse_args()
    run(external_output(a.out),a.titan.resolve(),a.case,a.world,a.retain)

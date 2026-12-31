"""Generate and run paired workloads. Record the decision before either model runs."""
import argparse
from datetime import timedelta
from pathlib import Path
from planlock_v4 import predict,write,compare as check
from planlock_v5 import bundle,compare,read,require
from v4_observe import observe,verify_profiler
from v4_workloads import build,draw


def variants(spec,i):
    depth=len(spec["policies"])
    base=[None]*depth
    base[0]=False
    candidate=base.copy()
    if i%3 in (0,2):
        candidate[0]=True
    if i%3 in (1,2):
        candidate[1]=False
    return [dict(spec,root=False,policies=p) for p in (base,candidate)]


def worker(rank,root,world):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.profiler import profile,ProfilerActivity
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),rank=rank,
                            world_size=world,timeout=timedelta(seconds=90))
    try:
        mesh=init_device_mesh("cpu",(2,2),mesh_dim_names=("dp_replicate","fsdp")) if world==4 else init_device_mesh("cpu",(2,))
        for i,spec in enumerate(read(root/"cases.json")):
            path=root/str(i)
            if rank==0:
                path.mkdir()
            dist.barrier()
            models=[]
            for label,conf in zip(("base","candidate"),variants(spec,i)):
                torch.manual_seed(110+i)
                model=build(conf,mesh)
                models.append(model)
                write(path/f"{label}-{rank}.json",predict(model))
            dist.barrier()
            if rank==0:
                pairs=[]
                for label in ("base","candidate"):
                    b=bundle([read(path/f"{label}-{j}.json") for j in range(world)],f"linear-{world}-{i}")
                    write(path/f"{label}.json",b)
                    pairs.append(b)
                from planlock_v6 import diagnose
                write(path/"decision.json",diagnose(*pairs))
            dist.barrier()
            x=torch.randn(4,spec["widths"][0],dtype=getattr(torch,spec["precision"]))+rank
            for label,model in zip(("base","candidate"),models):
                with observe() as events,profile(activities=[ProfilerActivity.CPU]) as prof:
                    output=model(x)
                    output.square().mean().backward()
                ops=verify_profiler(prof,events)
                prior=read(path/f"{label}-{rank}.json")
                require(check(prior["events"],events)["match"],"unexpected capture")
                write(path/f"{label}-{rank}-observed.json",dict(events=events,profiler=ops))
                if label=="base":
                    ref=output.detach()
                else:
                    torch.testing.assert_close(output,ref,rtol=0,atol=0)
            for x1,x2 in zip(*[m.parameters() for m in models],strict=True):
                torch.testing.assert_close(x1.grad.to_local(),x2.grad.to_local(),rtol=0,atol=0)
            write(path/f"numeric-{rank}.json",dict(output_equal=True,grad_equal=True))
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    from e0_reference_extractor import external_output
    import torch.multiprocessing as mp
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--world",type=int,choices=[2,4],required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--count",type=int,default=12)
    a=p.parse_args()
    root=external_output(a.out)
    root.mkdir(parents=True)
    write(root/"cases.json",[s for s in draw(a.seed,a.count*5) if len(s["policies"])>=3][:a.count])
    write(root/"params.json",dict(world=a.world,seed=a.seed,count=a.count))
    mp.spawn(worker,args=(root,a.world),nprocs=a.world,join=True)
    print("verified",a.count,"pairs",a.world,"ranks")


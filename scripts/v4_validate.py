import argparse,json,secrets
from datetime import timedelta
from pathlib import Path
from planlock_v4 import compare,predict,write
from v4_observe import observe,verify_profiler
from v4_workloads import build,draw


def worker(rank,root,n):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.profiler import profile,ProfilerActivity
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),rank=rank,
                            world_size=n,timeout=timedelta(seconds=90))
    try:
        mesh=init_device_mesh("cpu",(2,2),mesh_dim_names=("dp_replicate","fsdp")) if n==4 else init_device_mesh("cpu",(2,))
        rows=[]
        for i,spec in enumerate(json.loads((root/"cases.json").read_text())):
            torch.manual_seed(101+i)
            model=build(spec,mesh)
            plan=predict(model)
            write(root/f"{i}-{rank}-prior.json",plan)
            dist.barrier()
            x=torch.randn(4,spec["widths"][0],dtype=getattr(torch,spec["precision"]))+rank
            with observe() as events,profile(activities=[ProfilerActivity.CPU]) as prof:
                loss=model(x).square().mean()
                loss.backward()
            ops=verify_profiler(prof,events)
            if not torch.isfinite(loss) or any(p.grad is None for p in model.parameters()):
                raise ValueError("invalid run")
            row=dict(case=i,rank=rank,events=events,profiler=ops,**compare(plan["events"],events))
            rows.append(row)
        write(root/f"rank-{rank}.json",rows)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    from e0_reference_extractor import external_output
    import torch.multiprocessing as mp
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--world",type=int,choices=(2,4),required=True)
    p.add_argument("--seed",type=int,default=secrets.randbits(32))
    p.add_argument("--count",type=int,default=24)
    a=p.parse_args()
    root=external_output(a.out)
    root.mkdir(parents=True)
    write(root/"cases.json",list(draw(a.seed,a.count)))
    write(root/"params.json",dict(seed=a.seed,world=a.world,count=a.count))
    mp.spawn(worker,args=(root,a.world),nprocs=a.world,join=True)
    rows=[row for i in range(a.world) for row in json.loads((root/f"rank-{i}.json").read_text())]
    print(a.seed,len(rows),sum(r["match"] for r in rows))
    if not all(r["match"] for r in rows):
        raise SystemExit(1)

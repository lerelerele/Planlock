"""Paired distributed SGD step timings. Use a fresh directory for each run."""
import argparse
from datetime import timedelta
from pathlib import Path
from time import perf_counter_ns
from planlock_v4 import predict, write, compare
from planlock_v5 import bundle, read, require
from planlock_v7 import optimize
from v4_workloads import build
from v4_observe import observe


def experiment(rank, root, mesh, width, n):
    import torch
    import torch.distributed as dist
    path = root / str(width)
    if rank == 0:
        path.mkdir()
    dist.barrier()
    spec = dict(widths=[width]*7, policies=[True]*6, root=False, bias=True, precision="float32")
    models, opts = {}, {}
    for key in ("base","optimized"):
        if key == "optimized":
            decision = read(path/"decision.json")
            for layer in decision["reshard_after_forward"]:
                spec["policies"][int(layer)] = False
        torch.manual_seed(width)
        model = build(spec,mesh)
        models[key] = model
        opts[key] = torch.optim.SGD(model.parameters(),lr=0.01)
        prior = predict(model)
        write(path/f"{key}-{rank}.json",prior)
        dist.barrier()
        if key == "base" and rank == 0:
            b = bundle([read(path/f"base-{j}.json") for j in range(n)],f"linear6-{width}")
            limit = sum(u["events"][0]["output_bytes"] for u in prior["units"])//2
            write(path/"decision.json",optimize(b,limit))
        dist.barrier()
    torch.manual_seed(8000+rank)
    x = torch.randn(32,width)

    def step(key):
        opt = opts[key]
        opt.zero_grad(set_to_none=True)
        y = models[key](x)
        y.square().mean().backward()
        opt.step()
        return y.detach()

    for key in models:
        for _ in range(3):
            step(key)
        with observe() as events:
            step(key)
        prior = read(path/f"{key}-{rank}.json")
        require(compare(prior["events"],events)["match"],"Warm step mismatch")
        write(path/f"{key}-{rank}-events.json",events)
    rows = []
    for i in range(20):
        row = {}
        outputs = {}
        for key in (("base","optimized") if i%2==0 else ("optimized","base")):
            dist.barrier()
            start = perf_counter_ns()
            for _ in range(3):
                outputs[key] = step(key)
            row[key] = (perf_counter_ns()-start)/3e6
        torch.testing.assert_close(outputs["base"],outputs["optimized"],rtol=0,atol=0)
        rows.append(row)
    for a,b in zip(models["base"].parameters(),models["optimized"].parameters(),strict=True):
        for aa,bb in ((a,b),(a.grad,b.grad)):
            torch.testing.assert_close(aa.to_local(),bb.to_local(),rtol=0,atol=0)
    write(path/f"rank-{rank}.json",dict(rows=rows,outputs_equal=True,weights_equal=True,gradients_equal=True))


def worker(rank,root,n):
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),rank=rank,
                            world_size=n,timeout=timedelta(seconds=120))
    try:
        mesh = init_device_mesh("cpu",(2,2),mesh_dim_names=("dp_replicate","fsdp")) if n==4 else init_device_mesh("cpu",(2,))
        for width in (256,512,1024):
            experiment(rank,root,mesh,width,n)
            if rank==0:
                print("Verified",n,width,flush=True)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    import torch
    import torch.multiprocessing as mp
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--world",type=int,choices=(2,4),required=True)
    a=p.parse_args()
    root=a.out.resolve()
    root.mkdir(parents=True)
    write(root/"params.json",dict(world=a.world,torch=torch.__version__,cuda_devices=torch.cuda.device_count(),
                                  nccl=torch.distributed.is_nccl_available(),backend="gloo",device="cpu"))
    mp.spawn(worker,args=(root,a.world),nprocs=a.world,join=True)

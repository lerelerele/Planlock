"""Isolated memory validation. One fresh pair of workers per policy and repetition."""
import argparse
import gc
import json
import random
import time
from datetime import timedelta
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.tensor import DeviceMesh
from fixture import Body, plan
from v10_models import Decoder
from planlock_v4 import write
from planlock_v5 import require
from planlock_memory import proposals
from training import build, step, sync, inputs, digest, fingerprints, cpu_memory, trace


def worker(rank, root, cfg, key, rep):
    gpu = cfg["gpu"]
    device = torch.device("cuda",rank) if gpu else torch.device("cpu")
    if gpu:
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    dist.init_process_group("nccl" if gpu else "gloo", rank=rank, world_size=2,
                            init_method=(root/"store").as_uri(), timeout=timedelta(seconds=150),
                            **({"device_id":device} if gpu else {}))
    try:
        mesh=DeviceMesh(device.type,[0,1])
        policy=cfg["plans"][key]
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        net,opt,expected,count=build(mesh,device,cfg["width"],10,policy)
        init=digest(p.to_local() for p in net.parameters())
        warm=cfg["warm"]
        total=warm+1+cfg["steps"]
        profile=cfg["steps"] if gpu else 2
        checks={}
        outputs=[]
        samples=[]
        storage=[]
        startup={}
        for i in range(total):
            opt.zero_grad(set_to_none=True)
            batch=inputs(i+rep*1000,rank,device)
            if i==warm:
                pair,events=trace(net,opt,batch,expected)
            elif i<warm:
                pair=step(net,opt,batch)
            else:
                index=i-warm-1
                sync(device)
                dist.barrier()
                sync(device)
                if gpu:
                    if index==0:
                        startup=dict(startup_allocated=torch.cuda.max_memory_allocated(device),
                                     startup_reserved=torch.cuda.max_memory_reserved(device))
                    torch.cuda.reset_peak_memory_stats(device)
                    initial=torch.cuda.memory_allocated(device)
                if not gpu and index<profile:
                    # Keep profiler overhead out of step timing.
                    with torch.autograd.profiler.profile(profile_memory=True,use_kineto=True) as prof:
                        pair=step(net,opt,batch)
                    storage.append(cpu_memory(prof))
                    del prof
                else:
                    tic=time.perf_counter()
                    pair=step(net,opt,batch)
                    sync(device)
                    samples.append(1000*(time.perf_counter()-tic))
                    if gpu:
                        peak=torch.cuda.max_memory_allocated(device)
                        storage.append(dict(start_allocated=initial, peak_allocated=peak,
                                            increment=peak-initial,
                                            peak_reserved=torch.cuda.max_memory_reserved(device)))
            require(torch.isfinite(pair[0]).item(), "Nonfinite loss")
            outputs.append(dict(loss=pair[0].item(),digest=digest(pair)))
            if i in (0,warm,total-1):
                checks[str(i+1)]=fingerprints(net,opt,i+1)
            del pair,batch
        write(root/f"rank{rank}.json",dict(rank=rank,rep=rep,policy=key,parameters=count,
              device=torch.cuda.get_device_name(device) if gpu else "CPU",backend=dist.get_backend(),
              torch=str(torch.__version__),init=init,checks=checks,outputs=outputs,
              events=events,ms=samples,memory=storage,**startup))
    finally:
        dist.destroy_process_group()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--cpu",action="store_true",help="Gloo with CPU tensor profiling")
    parser.add_argument("--small",action="store_true",help="Small CPU smoke test only")
    parser.add_argument("--legacy",action="store_true",help="Also measure the E0.11 policy on CPU")
    parser.add_argument("--rounds",type=int,default=2)
    a=parser.parse_args()
    require(a.rounds in (1,2,4), "Expected one, two or four rounds")
    if not a.cpu:
        require(not a.small and not a.legacy, "Use the full model without the old high-memory policy on GPU")
        require(torch.cuda.device_count()>=2 and dist.is_nccl_available(), "Se necesitan dos GPU y NCCL")
    width=128 if a.small else 512
    spec=plan(Body(Decoder("deepseek",width,10)))
    policies=proposals(spec)
    keys=["base","compact","light"]
    if a.legacy:
        keys.append("legacy")
    orders=[]
    rng=random.Random(741)
    for rep in range(a.rounds):
        if rep%2==0:
            rest=keys[1:]
            rng.shuffle(rest)
            orders.append(["base"]+rest)
        else:
            orders.append(orders[-1][::-1])
    cfg=dict(gpu=not a.cpu,width=width,plans=policies,orders=orders,
             warm=2 if a.cpu else 8,steps=5 if a.cpu else 12)
    out=a.out.resolve()
    out.mkdir()
    write(out/"config.json",cfg)
    write(out/"plan.json",spec)
    gc.collect()
    for rep,order in enumerate(orders):
        for key in order:
            root=out/f"{rep}-{key}"
            root.mkdir()
            print(f"Ronda {rep+1}/{len(orders)}  {key}",flush=True)
            torch.multiprocessing.spawn(worker,args=(root,cfg,key,rep),nprocs=2)
            records=[json.loads((root/f"rank{i}.json").read_text()) for i in range(2)]
            peak=max(s["increment"] for r in records for s in r["memory"])
            print(f"  Pico adicional {peak/2**20:.3f} MiB",flush=True)
    from audit_memory import audit
    result=audit(out)
    write(out/"summary.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()


"""One-device SGD check or two-rank paired FSDP2 test."""
import argparse
import json
from pathlib import Path
from datetime import timedelta
from time import perf_counter
import torch
import torch.distributed as dist
import torch.nn.functional as F
from v10_models import Decoder
from v10_run import SIZES
from planlock_v4 import event,write,compare
from planlock_v5 import SCOPE,bundle,require
from planlock_v7 import optimize
from v10_capture import observe


def plan(model,kind,keep=()):
    # FP32, even dim 0, two ranks, one group per layer plus root.
    units=[]
    for name,params in [("layers."+str(i),list(m.parameters())) for i,m in enumerate(model.layers)]+[
            ("<root>",[p for k,p in model.named_parameters() if not k.startswith("layers.")])]:
        require(all(p.dtype==torch.float32 and p.size(0)%2==0 for p in params),"Unsupported shape")
        size=sum(p.numel()*4 for p in params)
        ag=event("AG",[0,1],size//2,size)
        again=name!="<root>" and name not in keep
        events=[ag]*(1+again)+[event("RS",[0,1],size,size//2)]
        units.append(dict(path=name,parameters=len(params),reshard=again,events=events))
    p=dict(schema=4,scope=SCOPE,units=units,events=[e for u in units for e in u["events"]])
    return bundle([p,p],kind)


def experiment(rank,args,kind,device,mesh):
    multi=mesh is not None
    gpu=device.type=="cuda"
    models={}
    optimizers={}
    plans={}
    keys=["base","optimized"] if multi else ["single"]
    decision=None
    for key in keys:
        torch.manual_seed(9001)
        d,n=SIZES[kind][args.target] if args.target else (128,2)
        net=Decoder(kind,d,n)
        count=sum(p.numel() for p in net.parameters())
        if multi:
            if key=="base":
                b=plan(net,kind)
                total=sum(u["events"][0]["output_bytes"] for u in b["plans"][0]["units"] if u["reshard"])
                decision=optimize(b,total//2)
                if rank==0:
                    write(args.out/f"{kind}-decision.json",decision)
            keep=decision["reshard_after_forward"] if key=="optimized" else {}
            if key=="base" and args.manual:
                remaining=decision["budget_per_rank"]
                for u in b["plans"][0]["units"]:
                    size=u["events"][0]["output_bytes"]
                    if u["reshard"] and size<=remaining:
                        keep[u["path"]]=False
                        remaining-=size
                if rank==0:
                    write(args.out/"manual-{}.json".format(kind),dict(keep=keep,unused=remaining))
            plans[key]=plan(net,kind,keep)["plans"][rank]
            from torch.distributed.fsdp import fully_shard
            for i,layer in enumerate(net.layers):
                fully_shard(layer,mesh=mesh,reshard_after_forward=f"layers.{i}" not in keep)
            fully_shard(net,mesh=mesh,reshard_after_forward=False)
        else:
            net.to(device)
        models[key]=net
        optimizers[key]=torch.optim.SGD(net.parameters(),lr=0.005)
    tokens=torch.randint(0,1024,(2,65),generator=torch.Generator().manual_seed(91+rank)).to(device)
    def step(key):
        opt=optimizers[key]
        opt.zero_grad(set_to_none=True)
        logits=models[key](tokens[:,:-1])
        loss=F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten())
        loss.backward()
        opt.step()
        return loss.detach()

    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    captures={}
    for key in keys:
        for i in range(2):
            step(key)
        if multi:
            with observe() as events:
                step(key)
            c=compare(plans[key]["events"],events)
            captures[key]=dict(events=events,comparison=c)
            write(args.out/f"{kind}-{rank}-{key}.json",captures[key])
            require(c["match"],"Collective inventory mismatch or unsupported PyTorch hooks")
    rows=[]
    for i in range(args.pairs):
        row={}
        for key in (keys if i%2==0 else keys[::-1]):
            if multi:
                dist.barrier()
            sync()
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
                start_bytes=torch.cuda.memory_allocated(device)
            t=perf_counter()
            loss=step(key)
            sync()
            elapsed=(perf_counter()-t)*1000
            values=dict(ms=elapsed,loss=loss.item())
            if gpu:
                values.update(peak_allocated=torch.cuda.max_memory_allocated(device),
                              start_allocated=start_bytes,peak_reserved=torch.cuda.max_memory_reserved(device))
            require(torch.isfinite(loss).item(),"Nonfinite loss")
            row[key]=values
            del loss
        if multi:
            torch.testing.assert_close(row["base"]["loss"],row["optimized"]["loss"],rtol=1e-5,atol=1e-6)
        rows.append(row)
    if multi:
        for a,b in zip(models["base"].parameters(),models["optimized"].parameters(),strict=True):
            for x,y in ((a,b),(a.grad,b.grad)):
                torch.testing.assert_close(x.to_local(),y.to_local(),rtol=1e-5,atol=1e-6)
    write(args.out/f"{kind}-{rank}.json",dict(rows=rows,parameters=count,matched=multi))


def worker(rank,args):
    device=torch.device("cuda",rank) if args.cuda else torch.device("cpu")
    torch.set_num_threads(1)
    if args.cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32=False
    mesh=None
    if args.world==2:
        from torch.distributed.device_mesh import init_device_mesh
        dist.init_process_group("nccl" if args.cuda else "gloo",rank=rank,world_size=2,
                                init_method=(args.out/"store").as_uri(),timeout=timedelta(seconds=150))
    try:
        if args.world==2:
            mesh=init_device_mesh(device.type,(2,))
        for kind in ("llama","deepseek"):
            experiment(rank,args,kind,device,mesh)
            if rank==0:
                print(kind,"OK",flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--world",type=int,choices=(1,2),required=True)
    p.add_argument("--cuda",action="store_true")
    p.add_argument("--pairs",type=int,default=12)
    p.add_argument("--target",type=int,choices=(0,50,150,500,1000),default=50)
    p.add_argument("--manual",action="store_true")
    a=p.parse_args()
    require(a.pairs>=2 and not a.pairs%2,"Need even sample count")
    require(not a.cuda or torch.cuda.device_count()>=a.world,"Insufficient GPUs")
    require(not (a.cuda and a.world==2) or dist.is_nccl_available(),"NCCL unavailable")
    a.out=a.out.resolve()
    a.out.mkdir(parents=True)
    write(a.out/"config.json",dict(world=a.world,cuda=a.cuda,torch=str(torch.__version__),pairs=a.pairs,
                                  target=a.target,manual=a.manual,gpus=[torch.cuda.get_device_name(i) for i in range(a.world)] if a.cuda else []))
    if a.world==2:
        torch.multiprocessing.spawn(worker,args=(a,),nprocs=2,join=True)
    else:
        worker(0,a)
    from v11_report import report
    summary=report(a.out)
    write(a.out/"summary.json",summary)
    print(json.dumps(summary,indent=2))

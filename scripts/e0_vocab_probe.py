"""Two-rank boundary check. CPU requires explicit --cpu. Default requires two GPUs."""
import torch, json, tempfile, argparse, copy
from pathlib import Path
import torch.distributed as dist
from torch.distributed.tensor import Shard,DeviceMesh
from torch.distributed.tensor.parallel import parallelize_module,RowwiseParallel,ColwiseParallel
from datetime import timedelta

def worker(rank,root,cpu):
    device=torch.device("cpu" if cpu else f"cuda:{rank}")
    if not cpu:
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(29)
    dist.init_process_group("gloo" if cpu else "nccl",rank=rank,world_size=2,
                            init_method=(root/"store").as_uri(),timeout=timedelta(seconds=90))
    try:
        mesh=DeviceMesh(device.type,[0,1])
        ref=torch.nn.Sequential(torch.nn.Embedding(2048,256),torch.nn.Linear(256,2048,bias=False)).to(device)
        tp=copy.deepcopy(ref)
        parallelize_module(tp,mesh,{"0":RowwiseParallel(input_layouts=Shard(0),output_layouts=Shard(0)),
                                    "1":ColwiseParallel(input_layouts=Shard(0),output_layouts=Shard(0))})
        x=torch.randint(2048,(4,16),device="cpu").to(device)
        x[:,0]=1023
        x[:,1]=1024
        t=x.roll(-1,1)
        def loss(y,labels):
            return torch.nn.functional.cross_entropy(y.flatten(0,1),labels.flatten(),reduction="sum")/64
        a=ref(x)
        loss(a,t).backward()
        b=tp(x.chunk(2)[rank].contiguous())
        loss(b,t.chunk(2)[rank]).backward()
        def delta(u,v):
            torch.testing.assert_close(u,v,rtol=2e-5,atol=2e-6)
            return (u-v).abs().max().item()
        errors={"logits":delta(a.chunk(2)[rank],b)}
        for name,p in tp.named_parameters():
            g=p.grad.redistribute(placements=p.placements).to_local()
            errors[name]=delta(ref.get_parameter(name).grad.chunk(2)[rank],g)
        info=dict(rank=rank,device="CPU" if cpu else torch.cuda.get_device_name(rank),
                  backend=dist.get_backend(),torch=torch.__version__,max_abs=errors)
        (root/f"{rank}.json").write_text(json.dumps(info))
        dist.barrier()
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",action="store_true")
    args=p.parse_args()
    if not args.cpu and (torch.cuda.device_count()<2 or not dist.is_nccl_available()):
        raise SystemExit("Se necesitan dos GPU visibles y NCCL.")
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder).resolve()
        torch.multiprocessing.spawn(worker,args=(root,args.cpu),nprocs=2)
        print(json.dumps([json.loads((root/f"{i}.json").read_text()) for i in range(2)]))


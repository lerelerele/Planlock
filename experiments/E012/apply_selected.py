"""Rebuild the selected E0.12 model in a new pair of workers and check one update."""
import argparse
import tempfile
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.distributed.tensor import DeviceMesh
from planlock_v5 import require
from training import build, inputs, digest, fingerprints, trace
from audit_memory import audit, read


def calibrated_build(out,mesh,device):
    out=Path(out)
    result=audit(out)
    require(result==read(out/"summary.json"),"Selection mismatch")
    cfg=read(out/"config.json")
    rank=dist.get_rank()
    meta=read(out/"0-base"/f"rank{rank}.json")
    label=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
    require(dist.get_world_size()==2 and dist.get_backend()==meta["backend"] and
            label==meta["device"] and str(torch.__version__)==meta["torch"] and
            cfg["gpu"]==(device.type=="cuda"), "Recalibrate on this platform")
    net,opt,expected,_=build(mesh,device,cfg["width"],10,result["selected_policy"])
    require(digest(p.to_local() for p in net.parameters())==meta["init"], "Initialization drift")
    return net,opt,expected


def worker(rank,root,out,gpu):
    device=torch.device("cuda",rank) if gpu else torch.device("cpu")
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
        net,opt,expected=calibrated_build(out,mesh,device)
        meta=read(out/"0-base"/f"rank{rank}.json")
        pair,events=trace(net,opt,inputs(0,rank,device),expected)
        require(digest(pair)==meta["outputs"][0]["digest"], "Output drift")
        require(fingerprints(net,opt,1)==meta["checks"]["1"], "AdamW drift")
        require(events["tp"]==meta["events"]["tp"],"TP drift")
        print("Rank",rank,"OK",len(events["fsdp"]),"FSDP",flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    out=p.parse_args().out.resolve()
    gpu=read(out/"config.json")["gpu"]
    with tempfile.TemporaryDirectory() as t:
        torch.multiprocessing.spawn(worker,args=(Path(t).resolve(),out,gpu),nprocs=2)


"""Reduced CPU path checks on the calibration HEAD only."""
import os, sys, json, subprocess, argparse
from pathlib import Path
from collections import Counter
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require


from e0_model_config_trace import OVERRIDE_FIELDS,walk_configs,EXPECTED_COUNTS


def probe(pe,config,dims,rank,sp):
    import torch
    from torch.distributed.tensor import DTensor,Shard,Replicate
    from torch.profiler import profile,ProfilerActivity
    if pe=="PE_dense":
        from torchtitan.models.llama3.config_registry import llama3_debugmodel as factory
    else:
        from torchtitan.models.deepseek_v3.config_registry import deepseek_v3_debugmodel as factory
    torch.manual_seed(42)
    trainer=factory()
    for name in OVERRIDE_FIELDS:
        setattr(trainer.parallelism,name,config["overrides"][name])
    trainer.parallelism.enable_sequence_parallel=sp
    cfg=trainer.model_spec.model
    cfg.update_from_config(config=trainer)
    routes=[p for p,c in walk_configs(cfg) if c.sharding_config is not None]
    require(len(routes)==EXPECTED_COUNTS[pe],"config drift")
    net=cfg.build()
    net.init_states(buffer_device=torch.device("cpu"))
    mesh=dims.get_mesh("tp")
    results={}
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for name,mod in list(net.named_modules()):
            norm=name=="norm" or name.endswith((".ffn_norm",".attention_norm"))
            ffn=name.endswith((".feed_forward",".moe.shared_experts"))
            if not norm and not ffn and not name.endswith(".attention.wo"):
                continue
            x=torch.randn(1,16,256 if ffn else mod.weight.shape[-1])
            with torch.no_grad():
                ref=mod(x)
            if rank==0: print(pe,sp,name,flush=True)
            mod.parallelize(dims)
            weight=mod.w2.weight if ffn else mod.weight
            require(isinstance(weight,DTensor),name)
            placement=Shard(1) if (norm or ffn) and sp else Replicate() if (norm or ffn) else Shard(2)
            xlocal=x if isinstance(placement,Replicate) else x.chunk(2,placement.dim)[rank].contiguous()
            arg=DTensor.from_local(xlocal,mesh,[placement],run_check=False)
            with torch.no_grad(), torch.profiler.record_function("path/"+name):
                y=mod(arg)
            require(isinstance(y,DTensor),name+" local")
            target=ref.chunk(2,1)[rank] if y.placements[0]==Shard(1) else ref
            local=y.full_tensor() if str(y.placements[0]).startswith("P") else y.to_local()
            torch.testing.assert_close(local,target,rtol=2e-5,atol=2e-6)
            results[name]=dict(weight=str(weight.placements[0]),output=str(y.placements[0]),
                events=[],
                error=(local-target).abs().max().item())
    for event in prof.events():
        if event.key.startswith("c10d::"):
            scope=event.cpu_parent
            while scope and not scope.key.startswith("path/"):
                scope=scope.cpu_parent
            if scope:
                results[scope.key[5:]]["events"].append(event.key)
    return dict(configured=len(routes),modules=results)


def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    import torchtitan.distributed.parallel_dims as pd
    pd.device_type='cpu'  # CPU-only mesh for this fixture
    from torchtitan.distributed.parallel_dims import ParallelDims
    torch.set_num_threads(1)
    manifest=read(MANIFEST)
    data=dict(reference_sha=REFERENCE_SHA,manifest_sha256=digest(manifest),
              rank=rank,torch=torch.__version__,models={},e0_closed=False)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=2,timeout=timedelta(seconds=90))
    try:
        dims=ParallelDims(dp_replicate=1,dp_shard=1,cp=1,tp=2,pp=1,ep=1,world_size=2)
        dims.build_mesh()
        for pe,cfg in manifest["pes"].items():
            data["models"][pe]={}
            for sp in (True,False):
                data["models"][pe]["sp" if sp else "control"]=probe(pe,cfg,dims,rank,sp)
                (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("titan",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    titan=args.titan.resolve()
    def git(*args):
        return subprocess.check_output(["git","-C",str(titan),*args],text=True).strip()
    require(git("rev-parse","HEAD")==REFERENCE_SHA and not git("status","--porcelain"),"Check reference")
    root=external_output(args.out)
    root.mkdir(exist_ok=False)
    import torch.multiprocessing as mp
    mp.spawn(worker,args=(root,titan),nprocs=2)

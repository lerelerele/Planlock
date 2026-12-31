"""One microbatch through two CPU stages on the PE_moe mesh, with reference derivatives."""
import sys,os,subprocess,argparse,json
from pathlib import Path
from datetime import timedelta
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import fully_shard
    from torch.profiler import profile,ProfilerActivity
    import torchtitan.distributed.parallel_dims as pd
    from torchtitan.models.llama3 import model_registry
    pd.device_type="cpu"
    torch.set_num_threads(1)
    torch.manual_seed(321)
    manifest=read(MANIFEST)
    cfg=manifest["pes"]["PE_dense"]
    g=cfg["grados"]
    world=g["dp_s"]*g["dp_r"]*g["cp"]
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=world,timeout=timedelta(seconds=100))
    try:
        dims=pd.ParallelDims(dp_replicate=g["dp_r"],dp_shard=g["dp_s"],cp=g["cp"],tp=1,pp=1,ep=1,world_size=world)
        dims.build_mesh()
        groups={key:dist.get_process_group_ranks(dims.get_mesh(key).get_group())
                for key in ["dp_replicate","fsdp","cp"]}
        mesh=dims.get_mesh(["dp_replicate","fsdp"])
        net=model_registry("debugmodel",attn_backend="flex").model.build()
        net.init_states(buffer_device=torch.device("cpu"))
        modules=[m for n,m in net.named_modules() if n.endswith("norm")]
        require(len(modules)==13,"norms")
        # Group thirteen real norm parameters into a single unit for a mechanical check.
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers=torch.nn.ModuleList(modules)
            def forward(self,x):
                return torch.stack([m(x) for m in self.layers])
        model=Probe()
        def example(i):
            return torch.randn(1,8,256,generator=torch.Generator().manual_seed(850+i))
        for i in range(world):
            y=model(example(i))
            if i==rank: ref=y.detach()
            (y.sum()/world).backward()
        gradients=[p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        fully_shard(model,mesh=mesh,reshard_after_forward=True)
        x=example(rank)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            output=model(x)
            output.sum().backward()
        events=[e.key for e in prof.events() if e.key.startswith("c10d::")]
        torch.testing.assert_close(output,ref,rtol=2e-5,atol=2e-6)
        diffs=[]
        for p,q in zip(model.parameters(),gradients,strict=True):
            actual=p.grad.to_local()
            expected=q.chunk(4)[groups["fsdp"].index(rank)]
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
            diffs.append((actual-expected).abs().max().item())
        cp=dims.get_mesh("cp").get_group()
        parts=[torch.empty_like(x) for _ in range(2)]
        dist.all_gather(parts,x,group=cp)
        torch.testing.assert_close(torch.cat(parts,dim=1),torch.cat([example(i) for i in groups["cp"]],dim=1))
        data=dict(rank=rank,groups=groups,reference=REFERENCE_SHA,manifest=digest(manifest),
                  torch=torch.__version__,backend=dist.get_backend(),events=events,
                  cp_gather=True,norms=len(diffs),grad_error=max(diffs),output_error=(output-ref).abs().max().item())
        (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
        if rank==0:print(data,flush=True)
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
    mp.spawn(worker,args=(root,titan),nprocs=8)

"""Validate automatic HSDP on CPU against a full-batch single-process SGD reference."""
import argparse
import copy
import json
from datetime import timedelta
from pathlib import Path
from e0_reference_extractor import external_output, validate_hsdp_trace


def worker(rank,root,precision,compat,case,titan=None):
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.profiler import profile, ProfilerActivity
    torch.set_num_threads(1)
    dtype=getattr(torch,precision)
    tol=1e-11 if dtype==torch.float64 else 2e-6
    dist.init_process_group("gloo",rank=rank,world_size=4,init_method=(root/"store").as_uri(),
                            timeout=timedelta(seconds=80))
    try:
        mesh=init_device_mesh("cpu",(2,2),mesh_dim_names=("dp_replicate","fsdp"))
        torch.manual_seed(42)
        if case=="tiny":
            dim,width=8,16
            model=nn.Sequential(nn.Linear(dim,width),nn.ReLU(),nn.Linear(width,dim)).to(dtype)
            parts=(model[0],model[2],model)
        else:
            spec=json.loads((Path(__file__).resolve().parents[1]/"e0-manifest-candidate.json").read_text(encoding="utf8"))
            pe=spec["pes"]["PE_dense" if case=="llama" else "PE_moe"]
            sym=pe["simbolos"]
            dim=sym["D"]
            width={"llama":sym["F"],"deepseek_dense":sym.get("Fd"),
                   "deepseek_shared":sym["F"]*pe["arquitectura"].get("shared_experts",1)}[case]
            class FFN(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.w1=nn.Linear(dim,width,bias=False)
                    self.w2=nn.Linear(width,dim,bias=False)
                    self.w3=nn.Linear(dim,width,bias=False)
                def forward(self,x):
                    return self.w2(torch.nn.functional.silu(self.w1(x))*self.w3(x))
            model=nn.Sequential(FFN()).to(dtype)
            parts=(model[0],model)
        ref=copy.deepcopy(model)
        if titan:
            import sys
            sys.path.insert(0,str(titan))
            from torchtitan.models.llama3.config_registry import llama3_debugmodel
            from torchtitan.models.deepseek_v3.config_registry import deepseek_v3_debugmodel
            registry=llama3_debugmodel if case=="llama" else deepseek_v3_debugmodel
            layers=registry().model_spec.model.layers
            cfg=layers[1].moe.shared_experts if case=="deepseek_shared" else layers[0].feed_forward
            model=nn.Sequential(cfg.build()).to(dtype)
            model.load_state_dict(ref.state_dict(),strict=True)
            parts=(model[0],model)
        for part in parts:
            fully_shard(part,mesh=mesh)
        opt=torch.optim.SGD(model.parameters(),lr=0.01)
        refopt=torch.optim.SGD(ref.parameters(),lr=0.01)
        steps=[]
        for step in range(3):
            xs=[torch.randn((4,dim),generator=torch.Generator().manual_seed(1000+4*step+j),
                            dtype=dtype) for j in range(4)]
            refopt.zero_grad(set_to_none=True)
            out=ref(torch.cat(xs))
            ref_loss=out.square().mean()
            ref_loss.backward()
            expected=out.chunk(4)[rank].detach()
            opt.zero_grad(set_to_none=True)
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                pred=model(xs[rank])
                if compat and step==0:
                    # Only the synchronous CPU all-reduce stream. No collective is replaced.
                    if torch.__version__.split("+")[0]!="2.7.1" or precision!="float64":
                        raise RuntimeError("Compatibility mode requires torch 2.7.1 CPU float64")
                    ctx=model._get_fsdp_state()._comm_ctx
                    stream=ctx.all_reduce_stream
                    if not isinstance(stream,torch.cpu.Stream):
                        raise RuntimeError("Unexpected stream")
                    def complete():
                        event=torch.cpu.Event()
                        event.record(stream)
                        return event
                    stream.record_event=complete
                loss=pred.square().mean()
                loss.backward()
                opt.step()
            refopt.step()
            torch.testing.assert_close(pred,expected,rtol=tol,atol=tol)
            diffs={"output":float((pred.detach()-expected).abs().max()),"grad":0.0,"weight":0.0}
            for (name,p),(other,q) in zip(model.named_parameters(),ref.named_parameters(),strict=True):
                if name!=other or p.grad is None or q.grad is None:
                    raise RuntimeError("parameter mismatch")
                for kind,left,right in (("grad",p.grad,q.grad),("weight",p,q)):
                    local=left.detach().to_local()
                    target=right.detach().chunk(2,dim=0)[rank%2]
                    torch.testing.assert_close(local,target,rtol=tol,atol=tol)
                    diffs[kind]=max(diffs[kind],(local-target).abs().max().item())
            events=[x.key for x in sorted(prof.events(),key=lambda x:x.time_range.start)
                    if x.key.startswith("c10d::")]
            steps.append(dict(dim=dim,width=width,step=step,loss=loss.item(),global_loss=ref_loss.item(),
                              max_abs_errors=diffs,events=events))
        (root/f"rank-{rank}.json").write_text(json.dumps(steps,indent=2))
    finally:
        dist.destroy_process_group()


def run(root,precision,compat,case,titan=None):
    import torch
    import torch.multiprocessing as mp
    root.mkdir(exist_ok=False,parents=True)
    mp.spawn(worker,args=(root,precision,compat,case,titan),nprocs=4,join=True)
    ranks=[json.loads((root/f"rank-{r}.json").read_text()) for r in range(4)]
    if not all(len(steps)==3 for steps in ranks):
        raise ValueError("incomplete")
    rows=[row for steps in ranks for row in steps]
    report=dict(status="REAL_CPU_GLOO_HSDP_MECHANICS_ONLY",backend="gloo",device="cpu",
                world_size=4,mesh=dict(dp_replicate=2,fsdp=2),torch_version=torch.__version__,
                precision=precision,cpu_event_adapter=compat,e0_closed=False,population_touched=False,
                torchtitan_registry=bool(titan),case=case,dim=rows[0]["dim"],width=rows[0]["width"],steps=3,rank_steps=len(rows),collective_operator_keys=sorted({k for r in rows for k in r["events"]}),
                max_abs_errors={key:max(r["max_abs_errors"][key] for r in rows)
                                for key in ("output","grad","weight")})
    for key in ("all_gather","reduce_scatter","all_reduce"):
        flags=[any(key.replace("_","") in event.replace("_","").lower()
                   for event in row["events"]) for row in rows]
        report[key+"_observed"]=any(flags)
        report["all_ranks_observed_"+key]=all(flags)
    validate_hsdp_trace(report)
    (root/"report.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--precision",choices=["float32","float64"],default="float64")
    parser.add_argument("--cpu-event-adapter",action="store_true")
    parser.add_argument("--case",choices=["tiny","llama","deepseek_dense","deepseek_shared"],default="tiny")
    parser.add_argument("--titan",type=Path)
    args=parser.parse_args()
    if args.titan:
        import subprocess
        from e0_reference_extractor import REFERENCE_SHA
        args.titan=args.titan.resolve()
        def git(*params):
            return subprocess.check_output(["git","-C",str(args.titan),*params],text=True).strip()
        if args.case=="tiny" or git("rev-parse","HEAD")!=REFERENCE_SHA or git("status","--porcelain"):
            parser.error("Use a non-tiny case with a clean, pinned TorchTitan checkout")
    run(external_output(args.output),args.precision,args.cpu_event_adapter,args.case,args.titan)

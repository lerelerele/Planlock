"""Reduced CPU path checks on the calibration HEAD only."""
import os, sys, json, subprocess, argparse
from pathlib import Path
from collections import Counter
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require


def observe(pe, config):
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torchtitan.models.common.attention import ScaledDotProductAttention
    if pe=="PE_dense":
        from torchtitan.models.llama3 import model_registry
    else:
        from torchtitan.models.deepseek_v3 import model_registry
    torch.manual_seed(42)
    model=model_registry("debugmodel",attn_backend="flex").model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    for layer in model.layers.values():
        layer.attention.inner_attention=ScaledDotProductAttention(None)
    modules=dict(model.named_modules())
    calls=Counter()
    pending={}
    consumers={}
    capture={}
    def hook(name):
        def record(m,args,out):
            calls[name]+=1
            if name.endswith((".attention.wo",".feed_forward.w2")):
                if pe=="PE_moe":
                    capture[name]=(args[0].detach(),m.weight.detach(),out.detach())
                pending[id(out)]=(out,name)
        return record
    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            for x in args:
                key=id(x)
                if key in pending:
                    ref,name=pending.pop(key)
                    consumers[name]=str(func)
            return func(*args,**(kwargs or {}))
    for name,m in modules.items():
        if name.endswith(("norm",".attention.wo",".feed_forward.w2",".moe")):
            m.register_forward_hook(hook(name))
    ids=torch.arange(16)[None,:]
    with Watch():
        logits=model(ids,positions=ids,attention_masks=None)
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),ids.flatten())
    loss.backward()
    D=config["simbolos"]["D"]
    norms={n:list(m.weight.shape) for n,m in modules.items() if n.endswith("norm")}
    for n in norms:
        g=modules[n].weight.grad
        require(calls[n]==1 and g is not None and torch.isfinite(g).all().item(),n)
    main=sorted(n for n,v in norms.items() if v==[D])
    require(len({id(modules[n].weight) for n in main})==len(main),"aliased norms")
    require(not pending and all(v=="aten.add.Tensor" for v in consumers.values()),str(consumers))
    return dict(loss=loss.item(),calls=dict(calls),norms=norms,main=main,
                consumers=consumers,finite_norm_gradients=True),capture


def tp(capture,rank):
    import torch
    from torch.distributed.tensor import DTensor,Shard,Partial
    from torch.distributed.device_mesh import init_device_mesh
    from torch.profiler import profile,ProfilerActivity
    mesh=init_device_mesh("cpu",(2,))
    results={}
    for name,(x,w,target) in capture.items():
        def split(t,dim):
            return DTensor.from_local(t.chunk(2,dim)[rank].contiguous(),mesh,[Shard(dim)])
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            a=torch.nn.functional.linear(split(x,2),split(w,1))
            require(isinstance(a.placements[0],Partial),"Expected partial sum")
            b=a.redistribute(placements=[Shard(1)])
            y=b.to_local()
        events=[e.key for e in prof.events() if e.key.startswith("c10d::")]
        require(len(events)==1 and "reduce_scatter" in events[0],str(events))
        ref=target.chunk(2,1)[rank]
        torch.testing.assert_close(y,ref,rtol=2e-5,atol=2e-6)
        results[name]=dict(events=events,placement=str(b.placements[0]),
                           max_error=(y-ref).abs().max().item(),shape=list(y.shape))
    return results


def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    torch.set_num_threads(1)
    manifest=read(MANIFEST)
    data=dict(reference_sha=REFERENCE_SHA,manifest_sha256=digest(manifest),
              rank=rank,torch=torch.__version__,models={},e0_closed=False)
    for pe,config in manifest["pes"].items():
        data["models"][pe],capture=observe(pe,config)
        if pe=="PE_moe":
            saved=capture
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=2,timeout=timedelta(seconds=80))
    try:
        data["tp"]=tp(saved,rank)
    finally:
        dist.destroy_process_group()
    (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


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

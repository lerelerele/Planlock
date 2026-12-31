"""Two pipeline stages and two expert owners per stage, two independent replicas."""
import sys,os,subprocess,argparse,json
from pathlib import Path
from datetime import timedelta
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"


def run(rank,root,dims):
    import torch
    import torch.distributed as dist
    from torch.distributed.pipelining import PipelineStage,Schedule1F1B
    from torchtitan.models.common.attention import ScaledDotProductAttention
    from torchtitan.models.deepseek_v3 import model_registry
    from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher
    torch.manual_seed(42)
    manifest=read(MANIFEST)
    cfg=manifest["pes"]["PE_moe"]
    parts=cfg["overrides"]["module_fqns_per_model_part"]
    require(cfg["overrides"]["pipeline_parallel_schedule"]=="1F1B","Schedule")
    pp=dims.get_mesh("pp")
    ep=dims.get_mesh("ep")
    owner=ep.get_local_rank()
    stage=pp.get_local_rank()
    replica=dims.get_mesh("efsdp").get_local_rank()
    model=model_registry("debugmodel",attn_backend="flex").model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    for layer in model.layers.values():
        layer.attention.inner_attention=ScaledDotProductAttention(None)
    pos=torch.arange(16)[None,:]
    def loss(y,t):
        return torch.nn.functional.cross_entropy(y.flatten(0,1),t.flatten())
    routes={}
    def watch(path):
        def capture(mod,args,out):
            routes.setdefault(path,[]).append(out[1].detach().clone())
        return capture
    for path,mod in model.named_modules():
        if path.endswith(".router"):mod.register_forward_hook(watch(path))
    class Partition(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mods=torch.nn.ModuleList([model.get_submodule(n) for n in parts[stage]])
        def forward(self,x):
            for path,mod in zip(parts[stage],self.mods):
                x=mod(x,attention_masks=None,positions=pos) if path.startswith("layers.") else mod(x)
            trace.append("F")
            x.register_hook(lambda grad:trace.append("B"))
            return x
    def owned(n):
        return any(n.startswith(p+".") for p in parts[stage])
    def expert(n):
        return ".inner_experts." in n
    def diff(a,b):
        return dict(max_abs=(a-b).abs().max().item(),outside=int((~torch.isclose(a,b,rtol=2e-5,atol=2e-6)).sum().item()))
    data=dict(rank=rank,stage=stage,replica=replica,owner=owner,parts=parts,reference=REFERENCE_SHA,
              manifest=digest(manifest),torch=torch.__version__,runs={})
    count=4
    batch=torch.randint(2048,(count,2,2,17),generator=torch.Generator().manual_seed(741+replica))
    tokens=batch[:,:,:,:16].contiguous()
    labels=batch[:,:,:,1:].contiguous()
    local=[]
    with torch.no_grad():
        for token in tokens:
            local.append(model(token[owner],positions=pos,attention_masks=None))
    local=torch.cat(local)
    local_routes={k:torch.cat(v) for k,v in routes.items()}
    routes.clear()
    predictions=[]
    for token,target in zip(tokens,labels):
        y=model(token.flatten(0,1),positions=pos,attention_masks=None)
        predictions.append(y.detach().chunk(2)[owner])
        (loss(y,target.flatten(0,1))/count).backward()
    ref=torch.cat(predictions)
    grads={n:(p.grad.chunk(2)[owner].clone() if expert(n) else p.grad) for n,p in model.named_parameters() if owned(n)}
    model.zero_grad(set_to_none=True)
    ref_routes=routes.copy()
    routes.clear()
    trace=[]
    loads={}
    calls={}
    def track(dispatcher,path):
        calls[path]=[]
        def wrap(method,op):
            def invoke(*args,**kwargs):
                calls[path].append(op)
                return method(*args,**kwargs)
            return invoke
        for op in ("_token_count_exchange","_dispatch_token_exchange","_combine_token_exchange"):
            setattr(dispatcher,op,wrap(getattr(dispatcher,op),op))
    def count_hook(path):
        def capture(mod,args):
            loads.setdefault(path,[]).append(args[1].tolist())
        return capture
    for i,layer in model.layers.items():
        if not owned("layers."+str(i)+".moe") or not getattr(layer,"moe",None):continue
        re=layer.moe.routed_experts
        router=AllToAllTokenDispatcher(AllToAllTokenDispatcher.Config(num_experts=8,top_k=3))
        router.wire_meshes(ep_mesh=ep)
        track(router,"layers."+str(i)+".moe.router")
        re.token_dispatcher=router
        for n,p in list(re.inner_experts.named_parameters()):
            setattr(re.inner_experts,n,torch.nn.Parameter(p.detach().chunk(2)[owner].clone()))
        re.inner_experts.register_forward_pre_hook(count_hook("layers."+str(i)+".moe.router"))
    if rank==0:print("Reference ready",flush=True)
    inputs=tokens[:,owner].flatten(0,1).contiguous()
    targets=labels[:,owner].flatten(0,1).contiguous()
    hidden=torch.empty(2,16,256,requires_grad=True)
    a=hidden if stage else inputs[:2]
    b=hidden if not stage else torch.empty(2,16,2048,requires_grad=True)
    pipe=PipelineStage(Partition(),stage,2,torch.device("cpu"),input_args=a,output_args=b,group=pp.get_group())
    sched=Schedule1F1B(pipe,count,loss_fn=loss)
    if stage==0:
        sched.step(inputs)
        delta=top=None
    else:
        logits=sched.step(target=targets)
        delta=diff(logits,ref)
        top=int((logits.argmax(-1)!=ref.argmax(-1)).sum().item())
    errors={}
    for n,p in model.named_parameters():
        if n not in grads:continue
        require(p.grad is not None,n)
        if not expert(n):
            dist.all_reduce(p.grad,group=ep.get_group())
        errors[n]=diff(p.grad/2,grads[n])
    changes={}
    for n,values in routes.items():
        expected=torch.cat([v.chunk(2)[owner] for v in ref_routes[n]])
        torch.testing.assert_close(torch.cat(values).sort(-1).values,local_routes[n].sort(-1).values)
        changes[n]=int((torch.cat(values).sort(-1).values!=expected.sort(-1).values).sum().item())
    data.update(local_vs_joint=diff(local,ref) if stage else None,distributed_vs_local=diff(logits,local) if stage else None,
                calls=calls,trace=trace,output=delta,top1=top,grads=errors,changes=changes,loads=loads,
                expected_loads={n:[torch.bincount(v.flatten(),minlength=8).tolist() for v in ref_routes[n]] for n in routes})
    (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    print(rank,delta,changes,max(e["max_abs"] for e in errors.values()),sum(e["outside"] for e in errors.values()),flush=True)


def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    import torchtitan.distributed.parallel_dims as pd
    pd.device_type="cpu"
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),rank=rank,world_size=8,timeout=timedelta(seconds=100))
    try:
        dims=pd.ParallelDims(dp_replicate=1,dp_shard=2,cp=1,tp=2,pp=2,ep=2,world_size=8)
        dims.build_mesh()
        run(rank,root,dims)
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

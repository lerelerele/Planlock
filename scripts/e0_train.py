"""Two pipeline stages and two expert owners per stage, two synchronized replicas."""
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
    del predictions,ref,y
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
    import hashlib
    def fingerprint(t):
        return hashlib.sha256(t.detach().contiguous().numpy().data).hexdigest()
    params={n:p for n,p in model.named_parameters() if owned(n)}
    shadow={n:torch.nn.Parameter(p.detach().clone()) for n,p in params.items()}
    options=dict(lr=0.0001,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
    opt=torch.optim.AdamW(params.values(),**options,fused=True)
    control=torch.optim.AdamW(shadow.values(),**options,fused=False,foreach=False)
    data.update(options=options,backend=dist.get_backend(),optimizer="AdamW",fused=True)
    replica_group=dims.get_mesh("efsdp").get_group()
    stage_group=[dist.new_group(ranks=list(range(i,i+4))) for i in (0,4)][stage]
    for step in (1,2,3):
        trace.clear()
        loads.clear()
        routes.clear()
        for v in calls.values():v.clear()
        opt.zero_grad(set_to_none=True)
        control.zero_grad(set_to_none=True)
        if step>1:
            batch=torch.randint(2048,(count,2,2,17),generator=torch.Generator().manual_seed(741+replica+2*(step-1)))
            inputs=batch[:,owner,:,:16].flatten(0,1).contiguous()
            targets=batch[:,owner,:,1:].flatten(0,1).contiguous()
        if stage==0:
            sched.step(inputs)
            value=None
        else:
            logits=sched.step(target=targets)
            value=loss(logits.detach(),targets).item()
            if step==1:
                torch.testing.assert_close(logits,local,rtol=0,atol=0)
        if step==1:
            for n,v in routes.items():
                torch.testing.assert_close(torch.cat(v).sort(-1).values,local_routes[n].sort(-1).values)
        record=dict(loss=value,trace=trace.copy(),loads=dict(loads),calls={n:list(v) for n,v in calls.items()},
                    params={},sync_error=0.,full_grad_error=None if step>1 else 0.,
                    control_error=dict(weight=0.,exp_avg=0.,exp_avg_sq=0.))
        for n,p in params.items():
            require(p.grad is not None,n)
            # EP expert gradients already include both sources. All four input
            # partitions contribute equally to the global mean in either case.
            group=replica_group if expert(n) else stage_group
            pieces=[torch.empty_like(p.grad) for _ in range(dist.get_world_size(group))]
            dist.all_gather(pieces,p.grad.contiguous(),group=group)
            expected=torch.stack(pieces).double().sum(0).div_(4).float()
            if not expert(n):
                dist.all_reduce(p.grad,group=ep.get_group())
            dist.all_reduce(p.grad,group=replica_group)
            p.grad.div_(4)
            torch.testing.assert_close(p.grad,expected,rtol=2e-5,atol=2e-6)
            record["sync_error"]=max(record["sync_error"],(p.grad-expected).abs().max().item())
            if step==1:
                reference=grads[n]
                dist.all_reduce(reference,group=replica_group)
                reference.div_(2)
                torch.testing.assert_close(p.grad,reference,rtol=2e-5,atol=2e-6)
                record["full_grad_error"]=max(record["full_grad_error"],(p.grad-reference).abs().max().item())
            shadow[n].grad=p.grad.detach().clone()
            record["params"][n]=dict(before=fingerprint(p),grad=fingerprint(p.grad))
        grads.clear()
        opt.step()
        control.step()
        for n,p in params.items():
            q=shadow[n]
            a,b=opt.state[p],control.state[q]
            require(a["step"].item()==b["step"].item()==step,"AdamW step")
            for key in ("weight","exp_avg","exp_avg_sq"):
                u,v=(p.detach(),q.detach()) if key=="weight" else (a[key],b[key])
                require(torch.isfinite(u).all().item(),n)
                torch.testing.assert_close(u,v,rtol=2e-5,atol=2e-6)
                record["control_error"][key]=max(record["control_error"][key],(u-v).abs().max().item())
                record["params"][n][key]=fingerprint(u)
        data["runs"][str(step)]=record
        (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
        dist.barrier()
        if rank==0:print("Step",step,record["sync_error"],record["control_error"],flush=True)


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

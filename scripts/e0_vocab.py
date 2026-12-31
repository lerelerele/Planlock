"""Two pipeline stages and two expert owners per stage, native TP on attention and SwiGLU, FSDP2 and paired TP controls."""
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
        def __init__(self,net):
            super().__init__()
            self.mods=torch.nn.ModuleList([net.get_submodule(n) for n in parts[stage]])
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
    import copy,hashlib
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor,Shard
    refmodel=copy.deepcopy(model)
    for net in (refmodel,model):
        for i,layer in net.layers.items():
            if not owned("layers."+str(i)+".moe") or not getattr(layer,"moe",None):continue
            re=layer.moe.routed_experts
            router=AllToAllTokenDispatcher(AllToAllTokenDispatcher.Config(num_experts=8,top_k=3))
            router.wire_meshes(ep_mesh=ep)
            track(router,"layers."+str(i)+".moe.router")
            re.token_dispatcher=router
            for n,p in list(re.inner_experts.named_parameters()):
                setattr(re.inner_experts,n,torch.nn.Parameter(p.detach().chunk(2)[owner].clone()))
            re.inner_experts.register_forward_pre_hook(count_hook("layers."+str(i)+".moe.router"))
    shardmesh=dims.get_mesh("fsdp")
    require(dist.get_process_group_ranks(shardmesh.get_group())==dist.get_process_group_ranks(dims.get_mesh("efsdp").get_group()),"Owners")
    from torch.distributed.tensor.parallel import parallelize_module,ColwiseParallel,RowwiseParallel,PrepareModuleInput
    from torch.distributed.tensor import Replicate
    tp=dims.get_mesh("tp")
    require(tp.get_local_rank()==owner and replica==shardmesh.get_local_rank(),"mesh coordinates")
    def tensor_parallel(n):
        return n in ("tok_embeddings.weight","lm_head.weight") or ".feed_forward." in n or ".shared_experts." in n or any(".attention."+k+"." in n for k in ("wq","wkv_b","wo"))
    def as_local(t):
        return t.to_local() if isinstance(t,DTensor) else t
    from torch.utils._python_dispatch import TorchDispatchMode
    # Every process group this rank created, keyed by its c10d name. The label is the first
    # one-dimensional mesh that owns the group; the members are global ranks.
    world=dist.distributed_c10d._world
    labels={}
    for label in ("tp","ep","fsdp","pp")+tuple(sorted(dims.get_all_one_dimensional_meshes())):
        labels.setdefault(str(dims.get_mesh(label).get_group().group_name),label)
    labels.setdefault(str(dist.group.WORLD.group_name),"world")
    registry={str(n):dict(label=labels.get(str(n),"unlabeled"),members=sorted(world.pg_group_ranks[g]))
              for g,n in world.pg_names.items()}
    def group_name(args):
        for a in args:
            if isinstance(a,torch.ScriptObject):
                try:
                    return str(dist.ProcessGroup.unbox(a).group_name)
                except RuntimeError:
                    continue
        return None
    scope=[]
    events=[]
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            name=str(func)
            x=None
            pg=None
            if name.startswith("_c10d_functional.") and name.split(".")[1] in {
                "all_gather_into_tensor","reduce_scatter_tensor","all_reduce","all_to_all_single"}:
                x=args[0]
                pg=str(args[-1])
            elif name in ("c10d._allgather_base_.default","c10d._reduce_scatter_base_.default"):
                x=args[1]
                pg=group_name(args)
            elif name in ("c10d.allreduce_.default","c10d.send.default","c10d.recv_.default"):
                require(len(args[0])==1,"tensor list")
                x=args[0][0]
                pg=group_name(args)
            if x is not None:
                known=registry.get(pg)
                events.append(dict(site=scope[-1] if scope else "other",op=name,shape=list(x.shape),
                                   tensor_bytes=x.numel()*x.element_size(),
                                   group=known["label"] if known else "unresolved",
                                   group_name=pg,members=known["members"] if known else None))
            return func(*args,**(kwargs or {}))
    def mark(module,path):
        def start(m,args):
            scope.append(path)
        def end(m,args,out):
            require(scope.pop()==path,"scope")
        module.register_forward_pre_hook(start,prepend=True)
        module.register_forward_hook(end)
    def schedule(net,shard):
        part=Partition(net)
        for path,mod in zip(parts[stage],part.mods):
            if path in ("tok_embeddings","lm_head"):
                # Let DTensor handle masking instead of unwrapping weights in TorchTitan.
                if path=="tok_embeddings":
                    mod.forward=torch.nn.Embedding.forward.__get__(mod)
                style=RowwiseParallel if path=="tok_embeddings" else ColwiseParallel
                parallelize_module(mod,tp,style(input_layouts=Shard(0),output_layouts=Shard(0)))
                if shard:
                    mark(mod,path)
                    fully_shard(mod,mesh=shardmesh,reshard_after_forward=True)
                continue
            if not path.startswith("layers."):continue
            ffn=mod.moe.shared_experts if getattr(mod,"moe",None) else mod.feed_forward
            # Only token-wise operations span this boundary. Owners hold disjoint sequences.
            parallelize_module(ffn,tp,PrepareModuleInput(input_layouts=Shard(1),desired_input_layouts=Replicate(),use_local_output=True))
            parallelize_module(ffn,tp,{"w1":ColwiseParallel(),"w3":ColwiseParallel(),
                                       "w2":RowwiseParallel(output_layouts=Shard(1))})
            att=mod.attention
            # Reassemble distinct batch lanes, preserving causal sequence boundaries.
            parallelize_module(att,tp,PrepareModuleInput(input_layouts=(Shard(0),None,None),
                desired_input_layouts=(Replicate(),None,None),use_local_output=True))
            parallelize_module(att,tp,{"wq":ColwiseParallel(),"wkv_b":ColwiseParallel(),
                                       "wo":RowwiseParallel(output_layouts=Shard(0))})
            def sync_rope(module,args,out):
                # wkv_b already sums gradients for the compressed KV branch.
                def combine(g):
                    left,right=g.split([512,64],dim=-1)
                    right=right.contiguous().clone()
                    dist.all_reduce(right,group=tp.get_group())
                    return torch.cat((left,right),dim=-1)
                out.register_hook(combine)
            att.wkv_a.register_forward_hook(sync_rope)
            if shard:
                mark(ffn,path+".ffn")
                mark(att,path+".attention")
                for unit in (ffn,att.wq,att.wkv_b,att.wo):
                    fully_shard(unit,mesh=shardmesh,reshard_after_forward=True)
        if shard:
            for path,mod in zip(parts[stage],part.mods):
                if path.startswith("layers."):
                    fully_shard(mod,mesh=shardmesh,reshard_after_forward=True)
            fully_shard(part,mesh=shardmesh,reshard_after_forward=True)
        hidden=torch.empty(2,16,256,requires_grad=True)
        a=hidden if stage else tokens[0,owner]
        b=hidden if not stage else torch.empty(2,16,2048,requires_grad=True)
        pipe=PipelineStage(part,stage,2,torch.device("cpu"),input_args=a,output_args=b,group=pp.get_group())
        return Schedule1F1B(pipe,count,loss_fn=loss)
    serial=schedule(refmodel,False)
    sharded=schedule(model,True)
    options=dict(lr=0.0001,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01)
    params={n:p for n,p in model.named_parameters() if owned(n)}
    shadow={n:p for n,p in refmodel.named_parameters() if owned(n)}
    require(params.keys()==shadow.keys(),"parameters")
    opt=torch.optim.AdamW(params.values(),**options,fused=True)
    control=torch.optim.AdamW(shadow.values(),**options,fused=False,foreach=False)
    data.update(options=options,backend=dist.get_backend(),optimizer="AdamW",fused=True,
                groups=registry,
                members=dist.get_process_group_ranks(shardmesh.get_group()),
                owned_numel=sum(p.to_local().numel() for p in params.values()),
                reference_numel=sum(as_local(p).numel() for p in shadow.values()),
                tp_members=dist.get_process_group_ranks(tp.get_group()),
                placements={n:[str(v) for v in p.placements] for n,p in params.items() if tensor_parallel(n)})
    def fingerprint(t):
        return hashlib.sha256(t.detach().contiguous().numpy().data).hexdigest()
    def check(u,v):
        require(isinstance(u,DTensor) and u.placements[0].dim==0,"Expected FSDP shard")
        actual=u.detach().to_local()
        expected=as_local(v.detach()).chunk(2)[replica]
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
        return (actual-expected).abs().max().item()
    for step in (1,2,3):
        if rank==0:print("Starting",step,flush=True)
        opt.zero_grad(set_to_none=True)
        control.zero_grad(set_to_none=True)
        batch=torch.randint(2048,(count,2,2,17),generator=torch.Generator().manual_seed(741+replica+2*(step-1)))
        inputs=batch[:,owner,:,:16].flatten(0,1).contiguous()
        targets=batch[:,owner,:,1:].flatten(0,1).contiguous()
        def execute(sched):
            trace.clear()
            loads.clear()
            routes.clear()
            for v in calls.values():v.clear()
            if stage==0:
                sched.step(inputs)
                return None
            return sched.step(target=targets)
        y0=execute(serial)
        prior={k:torch.cat(v) for k,v in routes.items()}
        events.clear()
        import contextlib
        with Observe() if os.environ.get("PL_TRACE","1")=="1" else contextlib.nullcontext():
            y1=execute(sharded)
        if rank==0:print("events",len(events),events[:2],flush=True)
        require(set(prior)==set(routes),"routing")
        for n,v in routes.items():
            torch.testing.assert_close(torch.cat(v),prior[n])
            if step==1:torch.testing.assert_close(prior[n].sort(-1).values,local_routes[n].sort(-1).values)
        if stage:
            torch.testing.assert_close(y1,y0,rtol=2e-5,atol=2e-6)
            if step==1: dense_delta=dict(max_abs=(y1-local).abs().max().item(),outside=int((~torch.isclose(y1,local,rtol=2e-5,atol=2e-6)).sum()),top1=int((y1.argmax(-1)!=local.argmax(-1)).sum()))
        record=dict(events=events.copy(),loss=loss(y1,targets).item() if stage else None,trace=trace.copy(),
                    output_error=(y1-y0).abs().max().item() if stage else None,
                    loads=dict(loads),calls={n:list(v) for n,v in calls.items()},
                    params={},sync_error=0.,full_grad_error=None if step>1 else 0.,
                    control_error=dict(weight=0.,exp_avg=0.,exp_avg_sq=0.))
        if step==1 and stage:record["without_tp"]=dense_delta
        for n,p in params.items():
            q=shadow[n]
            require(p.grad is not None and q.grad is not None,n)
            if n in ("tok_embeddings.weight","lm_head.weight"):
                # PyTorch can materialize a replicated embedding gradient in the TP control.
                if q.grad.placements!=q.placements:q.grad=q.grad.redistribute(placements=q.placements)
            dist.all_reduce(as_local(q.grad),group=shardmesh.get_group())
            if not expert(n) and not tensor_parallel(n) and ".attention." not in n:
                dist.all_reduce(q.grad,group=ep.get_group())
                dist.all_reduce(p.grad.to_local(),group=ep.get_group())
            as_local(q.grad).div_(4)
            p.grad.to_local().div_(2)
            record["sync_error"]=max(record["sync_error"],check(p.grad,q.grad))
            if step==1:
                reference=grads[n]
                dist.all_reduce(reference,group=shardmesh.get_group())
                reference.div_(2)
                if tensor_parallel(n):reference=reference.chunk(2,dim=1 if (".w2." in n or ".wo." in n) else 0)[owner]
                try: torch.testing.assert_close(p.grad.to_local(),reference.chunk(2)[replica],rtol=2e-5,atol=2e-6)
                except AssertionError as e: raise ValueError(n) from e
                record["full_grad_error"]=max(record["full_grad_error"],check(p.grad,reference))
            record["params"][n]=dict(before=fingerprint(p.to_local()),grad=fingerprint(p.grad.to_local()))
        grads.clear()
        opt.step()
        control.step()
        for n,p in params.items():
            q=shadow[n]
            a,b=opt.state[p],control.state[q]
            require(a["step"].item()==b["step"].item()==step,"AdamW step")
            for key in ("weight","exp_avg","exp_avg_sq"):
                u,v=(p,q) if key=="weight" else (a[key],b[key])
                record["control_error"][key]=max(record["control_error"][key],check(u,v))
                record["params"][n][key]=fingerprint(u.to_local())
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



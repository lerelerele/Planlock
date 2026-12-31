"""Native PyTorch CPU pipeline schedules versus full-batch TorchTitan."""
import sys,os,subprocess,argparse,json
from pathlib import Path
from datetime import timedelta
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"


def run(rank,root,pe,seed):
    import torch
    from torch.distributed.pipelining import PipelineStage,ScheduleInterleaved1F1B,Schedule1F1B
    from torchtitan.models.common.attention import ScaledDotProductAttention
    if pe=="PE_dense":
        from torchtitan.models.llama3 import model_registry
    else:
        from torchtitan.models.deepseek_v3 import model_registry
    torch.manual_seed(42)
    manifest=read(MANIFEST)
    cfg=manifest["pes"][pe]
    parts=cfg["overrides"]["module_fqns_per_model_part"]
    name=cfg["overrides"]["pipeline_parallel_schedule"]
    require((name,len(parts))==(("Interleaved1F1B",4) if pe=="PE_dense" else ("1F1B",2)),"Schedule drift")
    model=model_registry("debugmodel",attn_backend="flex").model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    for layer in model.layers.values():
        layer.attention.inner_attention=ScaledDotProductAttention(None)
    batch=torch.randint(2048,(8,17),generator=torch.Generator().manual_seed(seed))
    tokens=batch[:,:16].contiguous()
    labels=batch[:,1:].contiguous()
    pos=torch.arange(16)[None,:]
    def loss(y,t):
        return torch.nn.functional.cross_entropy(y.flatten(0,1),t.flatten())
    routes={}
    def watch(path):
        def capture(mod,args,out):
            routes.setdefault(path,[]).append(out[1].detach().sort(-1).values)
        return capture
    for path,mod in model.named_modules():
        if path.endswith(".router"):mod.register_forward_hook(watch(path))
    ref=model(tokens,positions=pos,attention_masks=None)
    full_routes={n:v[0] for n,v in routes.items()}
    baseline=loss(ref,labels)
    baseline.backward()
    ref=ref.detach()
    grads={n:p.grad.clone() for n,p in model.named_parameters()}
    class Partition(torch.nn.Module):
        def __init__(self,index):
            super().__init__()
            self.index=index
            self.mods=torch.nn.ModuleList([model.get_submodule(n) for n in parts[index]])
        def forward(self,x):
            for path,mod in zip(parts[self.index],self.mods):
                x=mod(x,attention_masks=None,positions=pos) if path.startswith("layers.") else mod(x)
            trace.append(["F",self.index])
            if x.requires_grad:
                x.register_hook(lambda grad:trace.append(["B",self.index]))
            return x
    def error(a,b):
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
        return (a-b).abs().max().item()
    data=dict(seed=seed,rank=rank,pe=pe,schedule=name,parts=parts,reference=REFERENCE_SHA,manifest=digest(manifest),
              torch=torch.__version__,tensors=len(grads),baseline=baseline.item(),runs={})
    def diff(a,b):
        return dict(max_abs=(a-b).abs().max().item(),outside=int((~torch.isclose(a,b,rtol=2e-5,atol=2e-6)).sum().item()))
    for count in (2,4,8):
        routes.clear()
        model.zero_grad(set_to_none=True)
        predictions=[]
        for token,target in zip(tokens.chunk(count),labels.chunk(count)):
            prediction=model(token,positions=pos,attention_masks=None)
            predictions.append(prediction.detach())
            (loss(prediction,target)/count).backward()
        serial=torch.cat(predictions)
        micrograds={n:p.grad.clone() for n,p in model.named_parameters()}
        serial_routes={n:torch.cat(v) for n,v in routes.items()}
        routes.clear()
        model.zero_grad(set_to_none=True)
        trace=[]
        local=list(range(rank,len(parts),2))
        def stage(i):
            hidden=torch.empty(8//count,16,256,requires_grad=True)
            a=hidden if i else tokens.chunk(count)[0]
            b=hidden if i<len(parts)-1 else torch.empty(8//count,16,2048,requires_grad=True)
            return PipelineStage(Partition(i),i,len(parts),torch.device("cpu"),input_args=a,output_args=b)
        stages=[stage(i) for i in local]
        schedule=(Schedule1F1B(stages[0],count,loss_fn=loss) if len(stages)==1 else
                  ScheduleInterleaved1F1B(stages,count,loss_fn=loss))
        losses=[]
        if rank==0:
            schedule.step(tokens)
            logits=delta=None
        else:
            y=schedule.step(target=labels,losses=losses)
            logits=error(y,serial)
            require(len(losses)==count,"Missing losses")
            delta=error(torch.stack(losses).mean(),baseline)
        errors={}
        from_full={}
        from_serial={}
        router={}
        for path,values in routes.items():
            selected=torch.cat(values)
            torch.testing.assert_close(selected,serial_routes[path])
            router[path]=int((selected!=full_routes[path]).sum().item())
        for n,p in model.named_parameters():
            owns=any(n.startswith(path+".") for i in local for path in parts[i])
            require(owns==(p.grad is not None),"Ownership "+n)
            if owns:
                errors[n]=error(p.grad,micrograds[n])
                from_full[n]=diff(p.grad,grads[n])
                from_serial[n]=diff(micrograds[n],grads[n])
        data["runs"][str(count)]=dict(top1_changed=int((serial.argmax(-1)!=ref.argmax(-1)).sum()),trace=trace,output_error=logits,loss_error=delta,grad_errors=errors,router=router,grad_vs_full=from_full,serial_grad_vs_full=from_serial,serial_vs_full=diff(serial,ref),scheduled_vs_full=diff(y,ref) if rank else None)
        print(pe,rank,count,len(trace),logits,max(errors.values()),flush=True)
        (root/f"{pe}-{seed}-{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),rank=rank,world_size=2,timeout=timedelta(seconds=80))
    try:
        for pe in ("PE_dense","PE_moe"):
            for seed in (741,742):
                run(rank,root,pe,seed)
                dist.barrier()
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

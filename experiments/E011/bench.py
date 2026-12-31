import argparse, json, statistics, time, copy
from pathlib import Path
from datetime import timedelta
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DeviceMesh,Shard
from torch.distributed.tensor.parallel import parallelize_module,RowwiseParallel,ColwiseParallel
from torch.utils._python_dispatch import TorchDispatchMode
from v10_models import Decoder
from planlock_v4 import event,write,compare
from planlock_v5 import SCOPE,bundle,require
from planlock_v7 import optimize

class Body(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.layers=m.layers
        self.norm=m.norm
    def forward(self,x):
        for layer in self.layers:
            x=layer(x)
        return self.norm(x)

def plan(m,keep=()):
    units=[]
    for i,layer in enumerate([*m.layers,m.norm]):
        root=i==len(m.layers)
        name="<root>" if root else "layers."+str(i)
        params=list(layer.parameters())
        require(all(p.shape[0]%2==0 and p.dtype==torch.float32 for p in params),"layout")
        size=sum(p.numel()*4 for p in params)
        again=not root and name not in keep
        events=[event("AG",[0,1],size//2,size)]*(1+again)+[event("RS",[0,1],size,size//2)]
        units.append(dict(path=name,parameters=len(params),reshard=again,events=events))
    p=dict(schema=4,scope=SCOPE,units=units,events=[e for u in units for e in u["events"]])
    return bundle([p,p],"e011-moe-body")

class Capture(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.fs=[]
        self.tp=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        op=str(func)
        def size(x):return x.numel()*x.element_size()
        if op in ("c10d._allgather_base_.default","c10d._reduce_scatter_base_.default"):
            self.fs.append(event("AG" if "gather" in op else "RS",[0,1],size(args[1]),size(args[0])))
        if op.startswith("_c10d_functional.") and op.split(".")[1] in ("all_gather_into_tensor","reduce_scatter_tensor","all_to_all_single","all_reduce"):
            self.tp.append([op,size(args[0])])
        return func(*args,**(kwargs or {}))

def run(rank,out,cpu,pairs):
    device=torch.device("cpu" if cpu else f"cuda:{rank}")
    if not cpu:
        torch.cuda.set_device(rank)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    dist.init_process_group("gloo" if cpu else "nccl",rank=rank,world_size=2,init_method=(out/"store").as_uri(),
                            timeout=timedelta(seconds=150),**({} if cpu else {"device_id":device}))
    try:
        mesh=DeviceMesh(device.type,[0,1])
        torch.manual_seed(9001)
        d,n=(128,4) if cpu else (512,10)
        m=Decoder("deepseek",d,n)
        body=Body(m)
        spec=plan(body)
        budget=sum(u["events"][0]["output_bytes"] for u in spec["plans"][0]["units"] if u["reshard"])//2
        choice=optimize(spec,budget)
        nets,opts,expected={},{},{}
        for key in ("base","optimized"):
            keep=choice["reshard_after_forward"] if key=="optimized" else {}
            net=copy.deepcopy(nn.Sequential(m.embed,body,m.head)).to(device)
            expected[key]=plan(net[1],keep)["plans"][rank]["events"]
            parallelize_module(net[0],mesh,RowwiseParallel(input_layouts=Shard(0),output_layouts=Shard(0)))
            parallelize_module(net[2],mesh,ColwiseParallel(input_layouts=Shard(0),output_layouts=Shard(0)))
            for i,layer in enumerate(net[1].layers):
                fully_shard(layer,mesh=mesh,reshard_after_forward=f"layers.{i}" not in keep)
            fully_shard(net[1],mesh=mesh,reshard_after_forward=False)
            nets[key]=net
            opts[key]=torch.optim.AdamW(net.parameters(),lr=1e-4,foreach=False)
        def sync():
            if not cpu:torch.cuda.synchronize()
        def step(k,batch):
            opt=opts[k]
            opt.zero_grad(set_to_none=True)
            logits=nets[k](batch[:,:-1].contiguous())
            loss=nn.functional.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
            loss.backward()
            for idx in (0,2):
                p=nets[k][idx].weight
                p.grad=p.grad.redistribute(placements=p.placements)
                p.grad.to_local().div_(2)
            opt.step()
            return loss.detach(),logits.detach()
        def check(a,b):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        def verify(i):
            for p,q in zip(nets["base"].parameters(),nets["optimized"].parameters(),strict=True):
                check(p.to_local(),q.to_local())
                if i:
                    if i<=3:check(p.grad.to_local(),q.grad.to_local())
                    for field in ("exp_avg","exp_avg_sq"):
                        check(opts["base"].state[p][field].to_local(),opts["optimized"].state[q][field].to_local())
                    for k,u in (("base",p),("optimized",q)):
                        require(opts[k].state[u]["step"].item()==i,"AdamW step")
        verify(0)
        ref_errors=None
        if cpu:
            ref=nn.Sequential(m.embed,body,m.head)
            joint=torch.cat([torch.randint(1024,(2,65),generator=torch.Generator().manual_seed(4100+j)) for j in (0,1)])
            ref_y=ref(joint[:,:-1].contiguous())
            nn.functional.cross_entropy(ref_y.flatten(0,1),joint[:,1:].flatten()).backward()
            ref_errors=dict(logits=0.,grad=0.)
        timings=[]
        traces={}
        losses=[]
        for i in range(3+pairs):
            batch=torch.randint(1024,(2,65),generator=torch.Generator().manual_seed(4100+2*i+rank)).to(device)
            order=["base","optimized"] if i%2 else ["optimized","base"]
            outputs={}
            grads={}
            row={}
            for k in order:
                if i==2:
                    cap=Capture()
                    with cap:outputs[k]=step(k,batch)
                    delta=compare(expected[k],cap.fs)
                    traces[k]=dict(comparison=delta,fsdp=cap.fs,tp=cap.tp)
                    require(delta["match"],str(delta))
                elif i<2:
                    outputs[k]=step(k,batch)
                else:
                    for opt in opts.values():opt.zero_grad(set_to_none=True)
                    sync()
                    dist.barrier()
                    sync()
                    if not cpu:
                        torch.cuda.reset_peak_memory_stats()
                        initial=torch.cuda.memory_allocated()
                    t=time.perf_counter()
                    loss,y=step(k,batch)
                    sync()
                    elapsed=(time.perf_counter()-t)*1000
                    extra=None if cpu else torch.cuda.max_memory_allocated()-initial
                    row[k]=dict(ms=elapsed,extra_bytes=extra)
                    outputs[k]=(loss.cpu(),y.cpu())
                    if i==pairs+2:grads[k]=[p.grad.to_local().detach().cpu().clone() for p in nets[k].parameters()]
                    del y,loss
            for a,b in zip(outputs["base"],outputs["optimized"]):check(a,b)
            losses.append(outputs["base"][0].item())
            if cpu and i==0:
                def refcheck(name,x,y):
                    target=y.detach().chunk(2)[rank]
                    torch.testing.assert_close(x,target,atol=2e-6,rtol=2e-5)
                    ref_errors[name]=max(ref_errors[name],(x-target).abs().max().item())
                refcheck("logits",outputs["base"][1],ref_y)
                for p,q in zip(nets["base"].parameters(),ref.parameters(),strict=True):
                    refcheck("grad",p.grad.to_local(),q.grad)
            if grads:
                for g,h in zip(grads['base'],grads['optimized'],strict=True):check(g,h)
            if i>=3:timings.append(row)
            if i<3 or i==pairs+2:verify(i+1)
        require(traces["base"]["tp"]==traces["optimized"]["tp"] and traces["base"]["tp"],"TP drift")
        write(out/f"rank{rank}.json",dict(rank=rank,device="CPU" if cpu else torch.cuda.get_device_name(rank),
              torch=str(torch.__version__),backend=dist.get_backend(),parameters=sum(p.numel() for p in m.parameters()),
              cpu_reference=ref_errors,choice=choice,traces=traces,timings=timings,losses=losses))
    finally:dist.destroy_process_group()

def report(out):
    rows=[json.loads((out/f"rank{i}.json").read_text()) for i in range(2)]
    a,b=rows
    require(a["choice"]==b["choice"] and a["traces"]==b["traces"],"peer disagreement")
    x,y=[a["traces"][k]["fsdp"] for k in ("base","optimized")]
    c=a["choice"]
    require(len(x)-len(y)==c["saved_calls_per_rank"] and sum(t["input_bytes"] for t in x)-sum(t["input_bytes"] for t in y)==c["saved_input_bytes_per_rank"],"savings")
    pairs=list(zip(a["timings"],b["timings"],strict=True))
    summary=dict(backend=a["backend"],parameters=a["parameters"],pairs=len(pairs),fsdp_calls=[len(x),len(y)],
                 saved_input_bytes_per_rank=c["saved_input_bytes_per_rank"],tp_calls_observed=len(a["traces"]["base"]["tp"]))
    times=[]
    for k in ("base","optimized"):
        t=[max(r[k]["ms"] for r in pair) for pair in pairs]
        times.append(t)
        med=statistics.median(t)
        summary[k]=dict(median_ms=med,tokens_s=256000/med,peak_increment_bytes=max((r[k]["extra_bytes"] for pair in pairs for r in pair if r[k]["extra_bytes"] is not None),default=None))
    change=[100*(1-v/u) for u,v in zip(*times)]
    summary.update(median_paired_reduction_pct=statistics.median(change),wins=sum(v>0 for v in change))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--cpu",action="store_true")
    args=p.parse_args()
    if not args.cpu:require(torch.cuda.device_count()>=2 and dist.is_nccl_available(),"Se necesitan dos GPU y NCCL")
    out=args.out.resolve()
    out.mkdir()
    torch.multiprocessing.spawn(run,args=(out,args.cpu,12),nprocs=2)
    s=report(out)
    write(out/"summary.json",s)
    print(json.dumps(s,indent=2))


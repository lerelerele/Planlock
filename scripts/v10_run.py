"""One CUDA device, mixed precision. Two-rank communication is a separate estimate."""
import argparse
import gc
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from torch.nn import functional as F
from v10_models import Decoder
from planlock_v4 import event
from planlock_v5 import SCOPE,bundle,require
from planlock_v7 import optimize

SIZES={"llama":{50:(640,10),150:(768,21),500:(1664,15),1000:(1792,26)},
       "deepseek":{50:(512,18),150:(896,18),500:(1920,13),1000:(2048,23)}}


def estimate(model,kind):
    groups=[(f"layers.{i}",list(m.parameters())) for i,m in enumerate(model.layers)]
    groups.append(("<root>",[p for k,p in model.named_parameters() if not k.startswith("layers.")]))
    units=[]
    for name,params in groups:
        require(all(p.dtype==torch.float32 and p.shape[0]%2==0 for p in params),"Expected even FP32 shards")
        size=sum(p.numel()*4 for p in params)
        again=name!="<root>"
        ag=event("AG",[0,1],size//2,size)
        events=[ag]*(1+again)+[event("RS",[0,1],size,size//2)]
        units.append(dict(path=name,parameters=len(params),reshard=again,events=events))
    rows=[e for u in units for e in u["events"]]
    plan=dict(schema=4,scope=SCOPE,units=units,events=rows)
    budget=sum(u["events"][0]["output_bytes"] for u in units if u["reshard"])//2
    decision=optimize(bundle([plan,plan],kind),budget)
    base=sum(e["input_bytes"] for e in rows)
    return dict(assumption="hypothetical two-rank FSDP2, FP32 collectives, per rank",
                base_calls=len(rows),base_input_bytes=base,
                optimized_calls=len(rows)-decision["saved_calls_per_rank"],
                optimized_input_bytes=base-decision["saved_input_bytes_per_rank"],decision=decision)


def describe(kind,target):
    d,n=SIZES[kind][target] if target else (128,2)
    with torch.device("meta"):
        m=Decoder(kind,d,n)
    count=sum(p.numel() for p in m.parameters())
    return dict(model=kind,target_millions=target,width=d,depth=n,parameters=count,
                estimated_fsdp=estimate(m,f"{kind}-{target}"))


def train(info,gpu,steps,cpu_bf16=False):
    device="cuda" if gpu else "cpu"
    amp=gpu or cpu_bf16
    batch,length=(2,256) if gpu else (1,32)
    torch.manual_seed(1010)
    with torch.device(device):
        model=Decoder(info["model"],info["width"],info["depth"])
    require(sum(p.numel() for p in model.parameters())==info["parameters"],"Size mismatch")
    optimizer=torch.optim.SGD(model.parameters(),lr=0.005,foreach=False)
    tokens=torch.randint(0,1024,(batch,length+1),device=device)
    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=amp):
            logits=model(tokens[:,:-1])
            loss=F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten())
        if amp:
            require(logits.dtype==torch.bfloat16,"BF16 not active")
        loss.backward()
        optimizer.step()
        return loss.detach()
    for _ in range(3):
        step()
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    rows=[]
    for i in range(steps):
        start=perf_counter()
        loss=step()
        if gpu:
            torch.cuda.synchronize()
        elapsed=perf_counter()-start
        value=loss.item()
        require(math.isfinite(value) and elapsed>0,"Invalid step")
        rows.append(dict(ms=1000*elapsed,loss=value))
    med=median(r["ms"] for r in rows)
    result=dict(status="ok",precision="BF16 autocast" if amp else "FP32",batch=batch,length=length,
                median_ms=med,tokens_per_second=1000*batch*length/med,measurements=rows)
    if gpu:
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def run(out,targets,steps,cpu_bf16=False,cpu=False):
    require(steps>=2 and targets and all(t in SIZES["llama"] for t in targets),"Invalid options")
    out.mkdir(parents=True)
    gpu=not cpu and torch.cuda.is_available()
    if not gpu:
        torch.set_num_threads(1)
    cfg=dict(torch=str(torch.__version__),cuda=torch.version.cuda,device="cuda:0" if gpu else "cpu",
             gpu=torch.cuda.get_device_name(0) if gpu else None,steps=steps,targets=targets)
    if gpu:
        cfg["bf16"]=torch.cuda.is_bf16_supported(including_emulation=False)
        cfg["free_bytes"],cfg["total_bytes"]=torch.cuda.mem_get_info()
    save(out/"config.json",cfg)
    print(cfg,flush=True)
    results=[]
    for target in targets+([] if gpu else [0]):
        for kind in SIZES:
            info=describe(kind,target)
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()
                info["free_before_bytes"]=torch.cuda.mem_get_info()[0]
            if not gpu and target:
                info.update(status="estimate_only")
            elif gpu and not cfg["bf16"]:
                info.update(status="skipped_bf16_unsupported")
            elif gpu and info["free_before_bytes"]<12*info["parameters"]+2**31:
                info.update(status="skipped_low_free_memory")
            else:
                try:
                    info.update(train(info,gpu,steps,cpu_bf16))
                except torch.cuda.OutOfMemoryError:
                    info.update(status="cuda_oom")
                except Exception as exc:
                    info.update(status="error",error=repr(exc))
            results.append(info)
            save(out/f"{kind}-{target}.json",info)
            save(out/"summary.json",[{k:v for k,v in r.items() if k not in ("measurements","estimated_fsdp")} for r in results])
            print(kind,info["parameters"],info["status"],round(info.get("tokens_per_second",0),1),
                  "tok/s",info.get("error",""),flush=True)
    if any(r["status"]=="error" for r in results):
        raise RuntimeError("One or more cases failed. See summary.json.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--targets",type=int,nargs="+",default=[50,150,500,1000])
    p.add_argument("--steps",type=int,default=10)
    p.add_argument("--cpu-bf16",action="store_true")
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args()
    run(a.out,list(dict.fromkeys(a.targets)),a.steps,a.cpu_bf16,a.cpu)

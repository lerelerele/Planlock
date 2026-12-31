"""Run independent training processes. The selector is outside the timed steps."""
import argparse
import gc
import statistics
import time
from pathlib import Path
from matrix import configuration, require, proposals, LABELS
import torch
from bench import worker
from fixture import Body, plan
from v10_models import Decoder
from planlock_v4 import write
from audit_memory import read


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--rounds",type=int,default=2)
    parser.add_argument("--seed",type=int,default=13041)
    parser.add_argument("--sweep",action="store_true")
    args=parser.parse_args()
    if not args.cpu:
        require(torch.cuda.device_count()>=2 and torch.distributed.is_nccl_available(),
                "Se necesitan dos GPU y NCCL")
    spec=plan(Body(Decoder("deepseek",512,10)))
    cfg=configuration(spec,not args.cpu,args.sweep,args.rounds,args.seed)
    out=args.out.resolve()
    out.mkdir()
    write(out/"config.json",cfg)
    write(out/"plan.json",spec)
    latencies=[]
    for i in range(51):
        t=time.perf_counter_ns()
        proposals(spec)
        latencies.append(time.perf_counter_ns()-t)
    write(out/"selector.json",dict(median_us=statistics.median(latencies[1:])/1000,
                                   samples_ns=latencies[1:]))
    gc.collect()
    for rep,order in enumerate(cfg["orders"]):
        for j,key in enumerate(order):
            root=out/f"{rep}-{key}"
            root.mkdir()
            print(f"Ronda {rep+1}/{args.rounds} · {j+1}/{len(order)} · {LABELS.get(key,key)}",flush=True)
            try:
                torch.multiprocessing.spawn(worker,args=(root,cfg,key,rep),nprocs=2)
            except Exception as exc:
                msg=str(exc)
                write(root/"failure.json",dict(key=key,round=rep,oom="out of memory" in msg.lower(),
                                                message=msg[-2200:]))
                raise
            records=[read(root/f"rank{r}.json") for r in range(2)]
            peak=max(s["increment"] for r in records for s in r["memory"])
            ms=statistics.median(max(x) for x in zip(*(r["ms"] for r in records),strict=True))
            print(f"  Pico adicional {peak/2**20:.2f} MiB · {ms:.2f} ms",flush=True)
    from report13 import audit, show
    result=audit(out)
    write(out/"summary.json",result)
    show(result)


if __name__=="__main__":
    main()

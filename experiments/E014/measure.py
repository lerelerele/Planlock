"""Fresh workers for each trial, no benchmark data in the source checkout."""
import time
from protocol import read, write, require


def run_trial(out,cfg,key,rep):
    import torch
    from bench import worker
    root=out/f"{rep}-{key}"
    root.mkdir()
    t=time.perf_counter()
    try:
        torch.multiprocessing.spawn(worker,args=(root,cfg,key,rep),nprocs=2)
    except Exception as exc:
        msg=str(exc)
        write(root/"failure.json",dict(key=key,rep=rep,oom="out of memory" in msg.lower(),detail=msg[-2200:]))
        raise
    seconds=time.perf_counter()-t
    rows=[read(root/f"rank{r}.json") for r in range(2)]
    peak=max(s["increment"] for row in rows for s in row["memory"])
    print(f"  {key} · incremento {peak/2**20:.2f} MiB · prueba {seconds:.1f} s",flush=True)
    return seconds

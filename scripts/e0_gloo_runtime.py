"""Cross-check explicit v3 operation order against PyTorch CPU profiler events."""
import json
import sys
import os
from datetime import timedelta
from pathlib import Path
from e0_explicit import analyze

DIGEST="8b58d293daa6c5fc0f6cd2cd6d87e8bcbfaccd26c33d07ae453266aa0371bcf8"
NAMES=("_token_count_exchange","_dispatch_token_exchange","_combine_token_exchange")


def isolated():
    """Only allow the three reviewed method bodies of the exact source blob."""
    import ast, hashlib, types
    import torch
    from torch.distributed._functional_collectives import all_to_all_single
    blob=(Path(__file__).parent/"dispatcher_reference.txt").read_bytes()
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("unexpected reference blob")
    tree=ast.parse(blob.decode("utf8"))
    ns={"all_to_all_single":all_to_all_single,"get_spmd_backend":lambda:"standard",
        "torch":types.SimpleNamespace(Tensor=torch.Tensor,compiler=types.SimpleNamespace(
          is_compiling=torch.compiler.is_compiling,_is_non_strict_tracing=lambda:False))}
    for n in NAMES:
        fn,=[f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name==n]
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<pinned-method>","exec"),ns)
    return ns


def run_case(name,x,dist,cases,ns):
    from types import SimpleNamespace
    pg=dist.group.WORLD
    if name not in NAMES:
        return getattr(cases,name)(x,pg)
    instance=SimpleNamespace(ep_mesh=pg)
    if name==NAMES[0]:
        return ns[name](instance,x,pg,2).reshape(-1)
    return ns[name](instance,x,pg,[2,2],[2,2])


def expectations(rank):
    total = [12,14,16,18]
    first = [1,2,3,4]
    return {**{n:[[1,2,11,12],[3,4,13,14]][rank] for n in NAMES},"reduce":total, "twice":[2*v for v in total], "send":first,
            "exchange":[[1,2,11,12],[3,4,13,14]][rank],
            "scatter":total[2*rank:2*rank+2],
            "send_then_reduce":[2,4,6,8], "reduce_then_send":total,
            "exchange_then_reduce":[4,6,24,26]}


def worker(rank, folder):
    import torch
    import torch.distributed as dist
    from torch.profiler import profile, ProfilerActivity
    import e0_gloo_cases as cases
    root = Path(folder)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=(root/"rendezvous").as_uri(), timeout=timedelta(seconds=30))
    try:
        ns=isolated()
        results = {}
        for name,expected in expectations(rank).items():
            x = torch.arange(1,5,dtype=torch.float32) + 10*rank
            dist.barrier()
            with profile(activities=[ProfilerActivity.CPU]) as prof:
                y = run_case(name,x,dist,cases,ns)
                if hasattr(y,"wait"):
                    y = y.wait()
                actual = y.tolist()
            events = sorted(prof.events(),key=lambda e:e.time_range.start)
            keys = [ev.key for ev in events if "::" in ev.key and not ev.key.startswith("aten::")]
            results[name] = dict(events=keys,actual=actual,expected=expected)
            (root/f"rank{rank}.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    finally:
        dist.destroy_process_group()


def validate(root,version):
    plans=json.loads((root/"predictions.json").read_text(encoding="utf8"))
    report={"torch":version,"backend":"gloo","world_size":2,"scope":"explicit CPU fixtures",
            "e0_closed":False,"population_touched":False,"comparisons":[]}
    mapping={"c10d::reduce_scatter_tensor_coalesced_":"reduce_scatter_tensor","c10d::allreduce_":"all_reduce","c10d::broadcast_":"broadcast",
             "c10d::alltoall_base_":"all_to_all_single",
             "c10d::_reduce_scatter_base_":"reduce_scatter_tensor"}
    for rank in range(2):
        data=json.loads((root/f"rank{rank}.json").read_text(encoding="utf8"))
        for name,expected in expectations(rank).items():
            item=data[name]
            prediction=plans[name]
            if prediction["status"]!="ok" or prediction["plan"][0]!="events" or len(prediction["plan"][1])!=1:
                raise ValueError(f"unresolved case {name}")
            predicted=[event[0].split(".")[-1] for event in prediction["plan"][1][0][1]]
            observed=[mapping.get(key,key) for key in item["events"] if key.startswith("c10d::")]
            report["comparisons"].append(dict(rank=rank,case=name,predicted=predicted,
                observed=observed,order_match=predicted==observed,output_match=item["actual"]==expected))
    report["passed"]=all(r["order_match"] and r["output_match"] for r in report["comparisons"])
    (root/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print("Gloo:",report["passed"])
    if not report["passed"]:
        raise ValueError("Check summary.json for mismatches")


def main(folder):
    import torch
    import torch.multiprocessing as mp
    folder=folder.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).with_name("e0_gloo_cases.py").read_text(encoding="utf8")
    plans={name:analyze(source,name) for name in expectations(0)}
    ref=Path(__file__).with_name("dispatcher_reference.txt").read_text(encoding="utf8")
    for n in NAMES:
        a=analyze(ref,n)
        if a["status"]!="ok" or a["plan"][0]!="if": raise ValueError(n)
        plans[n]={"status":"ok","plan":a["plan"][2],"branch":"standard, eager"}
    (folder/"predictions.json").write_text(json.dumps(plans,indent=2),encoding="utf8")
    mp.spawn(worker,args=(str(folder),),nprocs=2,join=True)
    print(torch.__version__, "Gloo",torch.distributed.is_gloo_available())
    validate(folder,torch.__version__)


if __name__=="__main__":
    from e0_reference_extractor import external_output
    main(external_output(Path(sys.argv[1])))

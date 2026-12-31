"""FSDP endpoint fixture. Two CPU ranks, no pipeline parallelism."""
import sys, os, subprocess, argparse, json
from pathlib import Path
from e0_map import external_output, REFERENCE_SHA
from planlock_v5 import require
from e0_ownership import endpoint_identity
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"


def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.profiler import profile,ProfilerActivity
    from datetime import timedelta
    from torchtitan.models.llama3 import model_registry as llama
    from torchtitan.models.deepseek_v3 import model_registry as moe
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=2,timeout=timedelta(seconds=90))
    result=[]
    try:
        mesh=init_device_mesh("cpu",(2,))
        for pe,registry in [("PE_dense",llama),("PE_moe",moe)]:
            for tied in (False,True):
                torch.manual_seed(42)
                cfg=registry("debugmodel",attn_backend="flex").model
                cfg.enable_weight_tying=tied
                model=cfg.build()
                model.init_states(buffer_device=torch.device("cpu"))
                ownership=endpoint_identity(model)
                require(ownership==("SHARED_PARAMETER" if tied else "DISTINCT_PARAMETERS"),ownership)
                pair=torch.nn.Sequential(model.tok_embeddings,model.lm_head)
                del model
                require((pair[0].weight is pair[1].weight)==tied,"Unexpected alias")
                tokens=torch.arange(16)[None,:]
                ref=pair(tokens).detach()
                count=sum(p.numel() for p in pair.parameters())
                fully_shard(pair,mesh=mesh,reshard_after_forward=True)
                with profile(activities=[ProfilerActivity.CPU]) as prof:
                    output=pair(tokens)
                    output.square().mean().backward()
                torch.testing.assert_close(output,ref)
                require((pair[0].weight is pair[1].weight)==tied,"Alias change")
                events=[e.key for e in prof.events() if e.key.startswith("c10d::")]
                require(sum("allgather" in e for e in events)==2, str(events))
                require(sum("reduce_scatter" in e for e in events)==1,str(events))
                result.append(dict(pe=pe,ownership=ownership,tied=tied,parameters=count,events=events,
                                   roles=["Embedding","LMHead"],reference_match=True))
        (root/f"rank{rank}.json").write_text(json.dumps(result,indent=2),encoding="utf8")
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

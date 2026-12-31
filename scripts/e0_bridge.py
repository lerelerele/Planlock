"""One microbatch through two CPU stages on the PE_moe mesh, with reference derivatives."""
import sys,os,subprocess,argparse,json
from pathlib import Path
from datetime import timedelta
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
CASES=("balanced","skew","empty")


def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    import torchtitan.distributed.parallel_dims as pd
    from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher
    pd.device_type="cpu"
    torch.set_num_threads(1)
    manifest=read(MANIFEST)
    cfg=manifest["pes"]["PE_moe"]
    g=cfg["grados"]
    world=g["dp_s"]*g["tp"]*g["pp"]
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=world,timeout=timedelta(seconds=100))
    try:
        dims=pd.ParallelDims(dp_replicate=1,dp_shard=g["dp_s"],cp=1,tp=g["tp"],pp=g["pp"],ep=g["ep"],world_size=world)
        dims.build_mesh()
        groups={}
        for key in ["pp","tp","ep","efsdp","fsdp"]:
            mesh=dims.get_mesh(key)
            members=dist.get_process_group_ranks(mesh.get_group())
            v=torch.tensor(rank+1)
            dist.all_reduce(v,group=mesh.get_group())
            require(v.item()==sum(i+1 for i in members),key)
            groups[key]=members
        ep=dims.get_mesh("ep")
        stage=groups["pp"].index(rank)
        peer=groups["pp"][1-stage]
        owner=ep.get_local_rank()
        E,K,D=[cfg["simbolos"][k] for k in ("E","K","D")]
        router=AllToAllTokenDispatcher(AllToAllTokenDispatcher.Config(num_experts=E,top_k=K))
        router.wire_meshes(ep_mesh=ep)
        data=dict(rank=rank,groups=groups,reference=REFERENCE_SHA,manifest=digest(manifest),
                  torch=torch.__version__,backend=dist.get_backend(),cases={})
        for j,case in enumerate(CASES):
            def ids(s):
                a=torch.arange(16)[:,None]+torch.arange(K)[None,:]+owner+s
                if case=="empty": return a%4
                if case=="skew": return torch.where(torch.arange(16)[:,None]<13,a%4,a%8)
                return a%8
            weights=torch.tensor([.5,.25,.25]).repeat(16,1)
            def scale(s):
                return ((ids(s)+1)*weights).sum(dim=1,keepdim=True)
            x0=(torch.arange(16*D).reshape(16,D)%17+groups["pp"][0]+j).float()/32
            x=x0.clone() if stage==0 else torch.empty_like(x0)
            if stage==1:
                dist.recv(x,src=peer,group=dims.get_mesh("pp").get_group())
                torch.testing.assert_close(x,x0*scale(0),rtol=0,atol=0)
            x.requires_grad_()
            indices=ids(stage)
            hist=torch.bincount(indices.flatten(),minlength=E)
            routed,counts,meta=router.dispatch(x,weights,indices,hist)
            expert=torch.arange(1+owner*4,5+owner*4).repeat_interleave(counts.long())
            y=router.combine(routed*expert[:,None],meta,x)
            if stage==0:
                dist.send(y.detach().contiguous(),dst=peer,group=dims.get_mesh("pp").get_group())
                dy=torch.empty_like(y)
                dist.recv(dy,src=peer,group=dims.get_mesh("pp").get_group())
                y.backward(dy)
            else:
                y.sum().backward()
                dist.send(x.grad.contiguous(),dst=peer,group=dims.get_mesh("pp").get_group())
            expected=scale(stage)*(scale(0) if stage else 1)*x0
            grad=(scale(1)*(scale(0) if not stage else 1)).expand_as(x)
            torch.testing.assert_close(y,expected,rtol=0,atol=0)
            torch.testing.assert_close(x.grad,grad,rtol=0,atol=0)
            data["cases"][case]=dict(sent=meta.input_splits,received=meta.output_splits,
                      counts=counts.tolist(),output_error=(y-expected).abs().max().item(),
                      grad_error=(x.grad-grad).abs().max().item())
            dist.barrier()
            (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
            if rank==0:print(case,"OK",flush=True)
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

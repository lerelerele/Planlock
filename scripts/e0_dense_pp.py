"""Four virtual stages on two CPU ranks, manual sequential scheduling."""
import sys,os,subprocess,argparse,json
from pathlib import Path
from datetime import timedelta
from e0_map import MANIFEST, REFERENCE_SHA, digest, read, external_output
from planlock_v5 import require
os.environ["TORCH_COMPILE_DISABLE"]="1"
os.environ["HF_HUB_OFFLINE"]="1"
def worker(rank,root,titan):
    sys.path.insert(0,str(titan))
    import torch
    import torch.distributed as dist
    from torchtitan.models.common.attention import ScaledDotProductAttention
    from torchtitan.models.llama3 import model_registry
    torch.set_num_threads(1)
    torch.manual_seed(42)
    manifest=read(MANIFEST)
    cfg=manifest["pes"]["PE_dense"]
    parts=cfg["overrides"]["module_fqns_per_model_part"]
    require(len(parts)==4 and cfg["grados"]["pp"]==2,"Layout")
    model=model_registry("debugmodel",attn_backend="flex").model.build()
    model.init_states(buffer_device=torch.device("cpu"))
    for layer in model.layers.values():
        layer.attention.inner_attention=ScaledDotProductAttention(None)
    tokens=torch.arange(16)[None,:]
    ref=model(tokens,positions=tokens,attention_masks=None)
    def loss(y):
        return torch.nn.functional.cross_entropy(y.flatten(0,1),tokens.flatten())
    loss(ref).backward()
    grads={name:p.grad.clone() for name,p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=2,timeout=timedelta(seconds=90))
    try:
        tape={}
        events=[]
        for i,paths in enumerate(parts):
            if i%2!=rank:continue
            if i:
                x=torch.empty(1,16,256)
                dist.recv(x,src=1-rank)
                events.append(["receive",i-1,i])
                x.requires_grad_()
            else:x=tokens
            y=x
            for name in paths:
                m=model.get_submodule(name)
                y=m(y,attention_masks=None,positions=tokens) if name.startswith("layers.") else m(y)
            tape[i]=(x,y)
            if i<3:
                dist.send(y.detach().contiguous(),dst=1-rank)
                events.append(["send",i,i+1])
            else:torch.testing.assert_close(y,ref,rtol=2e-5,atol=2e-6)
        for i in reversed(tape):
            x,y=tape[i]
            if i==3:loss(y).backward()
            else:
                g=torch.empty_like(y,memory_format=torch.contiguous_format)
                dist.recv(g,src=1-rank)
                events.append(["receive",i+1,i])
                y.backward(g)
            if i:
                dist.send(x.grad.contiguous(),dst=1-rank)
                events.append(["send",i,i-1])
        errors={}
        for name,p in model.named_parameters():
            if p.grad is not None:
                torch.testing.assert_close(p.grad,grads[name],rtol=2e-5,atol=2e-6)
                errors[name]=(p.grad-grads[name]).abs().max().item()
        data=dict(rank=rank,reference=REFERENCE_SHA,manifest=digest(manifest),torch=torch.__version__,
                  backend=dist.get_backend(),events=events,parts=parts,grad_errors=errors,
                  tensors=len(grads),output_error=(tape[3][1]-ref).abs().max().item() if rank else None)
        (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
        print(rank,len(errors),max(errors.values()))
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

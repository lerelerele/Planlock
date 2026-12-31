"""Evaluate the CPU attention substitution on single-document causal inputs."""
import os, json, sys, subprocess
from pathlib import Path
from e0_reference_extractor import REFERENCE_SHA,external_output

def run(root):
    import torch
    import torch.nn.attention.flex_attention as fa
    sys.path.insert(0,str(root))
    from torchtitan.models.common.attention import ScaledDotProductAttention
    from torchtitan.models.llama3 import model_registry as llama
    from torchtitan.models.deepseek_v3 import model_registry as deep
    torch.set_num_threads(1)
    fa._FLEX_ATTENTION_DISABLE_COMPILE_DEBUG=True
    report={}
    with torch.no_grad():
        for case,reg in (("llama",llama),("deepseek",deep)):
            torch.manual_seed(42)
            model=reg("debugmodel",attn_backend="flex").model.build()
            model.init_states(buffer_device=torch.device("cpu"))
            model.eval()
            pos=torch.arange(16)[None,:]
            inputs=[torch.randint(0,2048,(1,17),generator=torch.Generator().manual_seed(740+j))[:,:-1] for j in range(4)]
            masks=model.get_attention_masks(pos)
            captured=[]
            for layer in model.layers.values():
                if getattr(layer,"moe",None) is not None:
                    layer.moe.router.register_forward_hook(lambda mod,args,o: captured.append(o[1].clone()))
            target=[model(x,positions=pos,attention_masks=masks) for x in inputs]
            previous=list(captured)
            captured.clear()
            for layer in model.layers.values():
                layer.attention.inner_attention=ScaledDotProductAttention(None)
            report[case]=[]
            for i,(x,ref) in enumerate(zip(inputs,target)):
                y=model(x,positions=pos,attention_masks=None)
                changed=sum(int((a!=b).sum()) for a,b in zip(previous[i*5:i*5+5],captured[i*5:i*5+5],strict=True))
                report[case].append({"router_ids_checked":sum(a.numel() for a in previous[i*5:i*5+5]),
                    "router_id_differences":changed,"outside_tolerance":int((~torch.isclose(y,ref,rtol=2e-5,atol=2e-6)).sum()),
                    "logits":y.numel(),"max_abs_error":float((y-ref).abs().max()),
                    "argmax_matches":int((y.argmax(-1)==ref.argmax(-1)).sum()),
                    "close":torch.allclose(y,ref,rtol=2e-5,atol=2e-6)})
    return report

if __name__=="__main__":
    os.environ["TORCH_COMPILE_DISABLE"]="1"
    os.environ["HF_HUB_OFFLINE"]="1"
    root=Path(sys.argv[1]).resolve()
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()!=REFERENCE_SHA:
        raise ValueError("unexpected revision")
    d=run(root)
    external_output(Path(sys.argv[2])).write_text(json.dumps(d,indent=2,allow_nan=False))
    print(d)

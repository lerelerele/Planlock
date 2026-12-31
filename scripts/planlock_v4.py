"""Planlock v4: pre-forward buffer inventory for a single synchronized FSDP2 training step."""
from collections import Counter
import json
from pathlib import Path


class Review(ValueError):
    """The configured model lies outside the supported subset."""


def event(op, ranks, inp, out):
    return dict(op=op, ranks=list(ranks), input_bytes=inp, output_bytes=out)


def predict(model):
    """Inspect an initialized, wrapped model. Never run forward or inspect a trace."""
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FSDPModule
    if torch.__version__.split("+")[0]!="2.16.0":
        raise Review("Private metadata layout tested with torch 2.16.0 only")
    if not model.training or not isinstance(model,FSDPModule):
        raise Review("Expected a training-mode FSDP2 root")
    units=[]
    covered=set()
    for path,mod in model.named_modules():
        if not isinstance(mod,FSDPModule):
            continue
        state=mod._get_fsdp_state()
        for g in state._fsdp_param_groups:
            if g._use_post_forward_mesh or not g.reduce_grads or not g.all_reduce_grads:
                raise Review("Unsupported post-forward mesh or disabled synchronization")
            ag=dist.get_process_group_ranks(g._all_gather_process_group)
            rs=dist.get_process_group_ranks(g._reduce_scatter_process_group)
            if ag!=rs or len(ag)<2:
                raise Review("Unsupported shard group")
            again=g._reshard_after_forward and not (mod is model and state._auto_reshard_after_forward)
            size=0
            dtypes=set()
            for p in g.fsdp_params:
                tensor=p.sharded_param
                if not tensor.requires_grad or id(tensor) in covered:
                    raise Review("Frozen or repeated parameter")
                covered.add(id(tensor))
                if tensor.device.type!="cpu" or tensor.dtype not in (torch.float32,torch.float64):
                    raise Review("Only CPU float32/64")
                dtypes.add(tensor.dtype)
                if p.mp_policy.param_dtype is not None or p.mp_policy.reduce_dtype is not None:
                    raise Review("Mixed precision policy")
                size+=p.padded_sharded_param_size.numel()*tensor.element_size()
            if len(dtypes)!=1 or not size:
                raise Review("Mixed or empty group")
            gather=event("AG",ag,size,size*len(ag))
            events=[gather]+([gather.copy()] if again else [])
            events.append(event("RS",rs,size*len(rs),size))
            if g._is_hsdp:
                replicas=dist.get_process_group_ranks(g._all_reduce_process_group)
                events.append(event("AR",replicas,size,size))
            units.append(dict(path=path or "<root>",reshard=bool(again),
                              parameters=len(g.fsdp_params),events=events))
    if not units or covered!={id(p) for p in model.parameters()}:
        raise Review("Incomplete parameter coverage")
    return dict(schema=4,scope="single use of each trainable unit, one synchronized backward",
                units=units,events=[v for u in units for v in u["events"]])


def summary(events):
    return dict(counts=dict(Counter(x["op"] for x in events)),
                input_bytes=sum(x["input_bytes"] for x in events),
                output_bytes=sum(x["output_bytes"] for x in events))


def compare(expected,observed):
    def bag(rows):
        return Counter(json.dumps(x,sort_keys=True) for x in rows)
    a,b=bag(expected),bag(observed)
    return dict(match=a==b,expected=summary(expected),observed=summary(observed),
                missing=[json.loads(k) for k in (a-b).elements()],
                extra=[json.loads(k) for k in (b-a).elements()])


def write(path,data):
    with Path(path).open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)

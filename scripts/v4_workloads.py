"""Separate workload generator. No imported predictor code or numeric expected counts."""
import random

def draw(seed,count):
    rng=random.Random(seed)
    for i in range(count):
        depth=rng.randint(2,7)
        yield dict(widths=rng.sample(range(9,99),depth+1),precision=rng.choice(["float32","float64"]),
                   policies=[rng.choice([None,True,False]) for _ in range(depth)],
                   root=rng.choice([True,False]),bias=rng.choice([True,False]))


def build(spec,mesh):
    import torch
    from torch import nn
    from torch.distributed.fsdp import fully_shard
    widths=spec["widths"]
    model=nn.Sequential(*[nn.Linear(a,b,bias=spec["bias"]) for a,b in zip(widths,widths[1:])])
    model.to(getattr(torch,spec["precision"]))
    for layer,policy in zip(model,spec["policies"],strict=True):
        if policy is not None:
            fully_shard(layer,mesh=mesh,reshard_after_forward=policy)
    fully_shard(model,mesh=mesh,reshard_after_forward=spec["root"])
    return model

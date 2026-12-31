"""Observe real PyTorch calls and independently check counts against CPU profiler."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from planlock_v4 import event

@contextmanager
def observe():
    import torch.distributed as dist
    rows=[]
    def record(original,op):
        def wrapper(*args,**kw):
            def arg(i,key):
                return args[i] if len(args)>i else kw[key]
            if op=="AR":
                a=b=arg(0,"tensor")
            else:
                b=arg(0,"output")
                a=arg(1,"input")
            ranks=dist.get_process_group_ranks(kw["group"])
            result=original(*args,**kw)
            rows.append(event(op,ranks,a.numel()*a.element_size(),b.numel()*b.element_size()))
            return result
        return wrapper
    with ExitStack() as stack:
        for name,op in [("all_gather_single","AG"),("reduce_scatter_single","RS"),("all_reduce","AR")]:
            stack.enter_context(patch.object(dist,name,record(getattr(dist,name),op)))
        yield rows


def verify_profiler(prof,rows):
    mapping={"c10d::_allgather_base_":"AG","c10d::_reduce_scatter_base_":"RS","c10d::allreduce_":"AR"}
    ops=[mapping.get(x.key,x.key) for x in sorted(prof.events(),key=lambda z:z.time_range.start)
         if x.key.startswith("c10d::")]
    if Counter(ops)!=Counter(x["op"] for x in rows):
        raise ValueError(f"Unverified capture {ops} {rows}")
    return ops

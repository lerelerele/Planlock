"""Observe real PyTorch calls in one instrumented step."""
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
                if len(args)>i:
                    return args[i]
                return kw[key] if key in kw else kw[key+"_tensor"]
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
            if not hasattr(dist,name):
                name={"AG":"all_gather_into_tensor","RS":"reduce_scatter_tensor"}[op]
            stack.enter_context(patch.object(dist,name,record(getattr(dist,name),op)))
        yield rows




"""E0.11 model body, plan and collective instrumentation."""
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DeviceMesh,Shard
from torch.distributed.tensor.parallel import parallelize_module,RowwiseParallel,ColwiseParallel
from torch.utils._python_dispatch import TorchDispatchMode
from v10_models import Decoder
from planlock_v4 import event,write,compare
from planlock_v5 import SCOPE,bundle,require


class Body(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.layers=m.layers
        self.norm=m.norm
    def forward(self,x):
        for layer in self.layers:
            x=layer(x)
        return self.norm(x)

def plan(m,keep=()):
    units=[]
    for i,layer in enumerate([*m.layers,m.norm]):
        root=i==len(m.layers)
        name="<root>" if root else "layers."+str(i)
        params=list(layer.parameters())
        require(all(p.shape[0]%2==0 and p.dtype==torch.float32 for p in params),"layout")
        size=sum(p.numel()*4 for p in params)
        again=not root and name not in keep
        events=[event("AG",[0,1],size//2,size)]*(1+again)+[event("RS",[0,1],size,size//2)]
        units.append(dict(path=name,parameters=len(params),reshard=again,events=events))
    p=dict(schema=4,scope=SCOPE,units=units,events=[e for u in units for e in u["events"]])
    return bundle([p,p],"e011-moe-body")

class Capture(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.fs=[]
        self.tp=[]
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        op=str(func)
        def size(x):return x.numel()*x.element_size()
        if op in ("c10d._allgather_base_.default","c10d._reduce_scatter_base_.default"):
            self.fs.append(event("AG" if "gather" in op else "RS",[0,1],size(args[1]),size(args[0])))
        if op.startswith("_c10d_functional.") and op.split(".")[1] in ("all_gather_into_tensor","reduce_scatter_tensor","all_to_all_single","all_reduce"):
            self.tp.append([op,size(args[0])])
        return func(*args,**(kwargs or {}))


"""Train the E0.11 workload with one resident policy per worker."""
import hashlib
from functools import partial
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DeviceMesh, Shard
from torch.distributed.tensor.parallel import parallelize_module, RowwiseParallel, ColwiseParallel
from torch.utils.checkpoint import checkpoint
from v10_models import Decoder
from fixture import Body, Capture, plan
from planlock_v4 import compare
from planlock_v5 import require


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build(mesh, device, width, depth, policy):
    torch.manual_seed(9001)
    model = Decoder("deepseek", width, depth)
    net = nn.Sequential(model.embed, Body(model), model.head)
    expected = plan(net[1], policy["keep"])["plans"][dist.get_rank()]["events"]
    count = sum(p.numel() for p in net.parameters())
    # Move one block at a time. Never place a second model on this device.
    parallelize_module(net[0].to(device), mesh, RowwiseParallel(input_layouts=Shard(0), output_layouts=Shard(0)))
    parallelize_module(net[2].to(device), mesh, ColwiseParallel(input_layouts=Shard(0), output_layouts=Shard(0)))
    for i, block in enumerate(net[1].layers):
        name = f"layers.{i}"
        if name in policy["recompute"]:
            # Replay only the deterministic computation INSIDE this FSDP unit.
            block.forward = partial(checkpoint, block.forward, use_reentrant=False, preserve_rng_state=False)
        fully_shard(block.to(device), mesh=mesh, reshard_after_forward=name not in policy["keep"])
    net[1].norm.to(device)
    fully_shard(net[1], mesh=mesh, reshard_after_forward=False)
    return net, torch.optim.AdamW(net.parameters(), lr=1e-4, foreach=False), expected, count


def inputs(i, rank, device):
    rng = torch.Generator().manual_seed(4100 + 2*i + rank)
    return torch.randint(1024, (2,65), generator=rng).to(device)


def step(net, opt, batch):
    logits = net(batch[:,:-1].contiguous())
    loss = nn.functional.cross_entropy(logits.flatten(0,1), batch[:,1:].flatten())
    loss.backward()
    for idx in (0,2):
        p = net[idx].weight
        p.grad = p.grad.redistribute(placements=p.placements)
        p.grad.to_local().div_(2)
    opt.step()
    return loss.detach(), logits.detach()


def trace(net, opt, batch, expected):
    cap = Capture()
    with cap:
        result = step(net, opt, batch)
    diff = compare(expected, cap.fs)
    require(diff["match"] and cap.tp, str(diff))
    return result, dict(fsdp=cap.fs, tp=cap.tp)


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        x = t.detach().cpu().contiguous().numpy()
        h.update(str((x.shape, x.dtype)).encode())
        h.update(x.data)
    return h.hexdigest()


def fingerprints(net, opt, i):
    params = list(net.parameters())
    require(all(opt.state[p]["step"].item()==i for p in params), "AdamW step")
    out = dict(weights=digest(p.to_local() for p in params),
               gradients=digest(p.grad.to_local() for p in params))
    for k in ("exp_avg", "exp_avg_sq"):
        out[k] = digest(opt.state[p][k].to_local() for p in params)
    return out


def tracked_step(net,opt,batch):
    # Track storage lifetimes rather than summing frees in the profiler thread.
    # This optional CPU dependency is not imported on CUDA.
    from torch.distributed._tools.mem_tracker import MemTracker
    mt=MemTracker()
    mt.track_external(net,opt,batch)
    def total(when):
        return mt.get_tracker_snapshot(when)[batch.device]["Total"]
    start=total("current")
    with mt:
        pair=step(net,opt,batch)
    peak=total("peak")
    return pair,dict(start_tracked=start,peak_tracked=peak,increment=peak-start,
                     end_delta=total("current")-start)


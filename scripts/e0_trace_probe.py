"""Short local-node collective before a native trace. This is not a training step."""
from datetime import timedelta
import os


def check(backend="nccl"):
    import torch
    import torch.distributed as dist

    rank, size = int(os.environ["LOCAL_RANK"]), int(os.environ["LOCAL_WORLD_SIZE"])
    device = "cpu"
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    dist.init_process_group(backend, timeout=timedelta(seconds=90))
    try:
        if dist.get_world_size() != size or dist.get_rank() != rank or dist.get_backend() != backend:
            raise RuntimeError("unexpected local probe topology")
        x = torch.tensor([rank + 1], dtype=torch.int32, device=device)
        dist.all_reduce(x)
        total = int(x.item())
        if total != size * (size + 1) // 2:
            raise RuntimeError("wrong all_reduce result")
        if rank == 0:
            print(f"PLANLOCK_PROBE_OK backend={backend} ranks={size} sum={total}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    check()

"""Reduced 2x2 mechanism check. Explicit collectives, not the FSDP runtime."""
from pathlib import Path
import json
import sys
from datetime import timedelta
import e0_reference_extractor as e


def gradient(torch, w, rank):
    w=w.detach().clone().requires_grad_()
    x=torch.tensor([1.,2.,3.,4.],dtype=w.dtype)+rank
    loss=(x.dot(w) - rank).square()
    return torch.autograd.grad(loss,w)[0]


def worker(rank,root):
    import torch
    import torch.distributed as dist
    from torch.profiler import profile, ProfilerActivity
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=(root/"store").as_uri(),
                            rank=rank,world_size=4,timeout=timedelta(seconds=45))
    try:
        # All ranks establish the same subgroups in the same order.
        groups=[dist.new_group(ranks=r) for r in ([0,1],[2,3],[0,2],[1,3])]
        shard=groups[rank//2]
        replica=groups[2+rank%2]
        base=torch.arange(1,5,dtype=torch.float64)
        local=base.chunk(2)[rank%2].clone()
        gathered=torch.empty_like(base)
        out=torch.empty_like(local)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            dist.all_gather_into_tensor(gathered,local,group=shard)
            grad=gradient(torch,gathered,rank)
            dist.reduce_scatter_tensor(out,grad,op=dist.ReduceOp.SUM,group=shard)
            dist.all_reduce(out,op=dist.ReduceOp.SUM,group=replica)
            out.div_(4)
            updated=local-0.01*out
        reference=sum(gradient(torch,base,r) for r in range(4))/4
        expected=(base-0.01*reference).chunk(2)[rank%2]
        torch.testing.assert_close(gathered,base)
        torch.testing.assert_close(updated,expected)
        keys=[v.key for v in sorted(prof.events(),key=lambda x:x.time_range.start)
              if v.key.startswith("c10d::")]
        data=dict(rank=rank,events=keys,updated=updated.tolist(),expected=expected.tolist(),
                  shard_members=dist.get_process_group_ranks(shard),
                  replica_members=dist.get_process_group_ranks(replica))
        (root/f"rank{rank}.json").write_text(json.dumps(data,indent=2))
    finally:
        dist.destroy_process_group()


def main(root):
    import torch
    import torch.multiprocessing as mp
    root.mkdir(exist_ok=False,parents=True)
    spec=Path(__file__).resolve().parents[1]/"e0-manifest-candidate.json"
    manifest=json.loads(spec.read_text(encoding="utf8"))
    params=e.dense_storage_catalog(manifest)
    grads=e.gradient_signature_catalog(manifest,params+e.moe_common_storage_catalog(manifest)+e.moe_storage_catalog(manifest))
    rows=e.dense_framework_templates(manifest,params,grads)
    expected=[(r.transition,r.communication_group) for r in rows[:3]]
    if any([(r.transition,r.communication_group) for r in rows[i:i+3]]!=expected
           for i in range(0,len(rows),3)):
        raise ValueError("nonuniform dense template families")
    (root/"templates.json").write_text(json.dumps(expected,indent=2))
    mp.spawn(worker,args=(root,),nprocs=4,join=True)
    mapping={"c10d::_allgather_base_":"AllGather","c10d::allgather_into_tensor_coalesced_":"AllGather",
             "c10d::_reduce_scatter_base_":"ReduceScatter",
             "c10d::reduce_scatter_tensor_coalesced_":"ReduceScatter","c10d::allreduce_":"AllReduce"}
    data=[json.loads((root/f"rank{i}.json").read_text()) for i in range(4)]
    for row in data:
        row["observed"]=[mapping.get(k,k) for k in row["events"]]
        i=row["rank"]
        row["matches"]=(row["observed"]==[x[0] for x in expected] and
                        row["shard_members"]==[2*(i//2),2*(i//2)+1] and
                        row["replica_members"]==[i%2,i%2+2])
    report=dict(torch=torch.__version__,backend="gloo",scope="explicit reduced 2x2, not FSDP",
                e0_closed=False,passed=all(row["matches"] for row in data),ranks=data)
    (root/"summary.json").write_text(json.dumps(report,indent=2))
    print(report["passed"],data[0])
    if not report["passed"]:
        raise ValueError("collective mismatch")


if __name__=="__main__":
    main(e.external_output(Path(sys.argv[1])))

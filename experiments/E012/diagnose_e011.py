"""Audit E0.11 extra memory from two original Kaggle rank records. Reads JSON only."""
import json, sys, zipfile, hashlib
from pathlib import Path
from planlock_v5 import require


def diagnosis(archive):
    with zipfile.ZipFile(archive) as z:
        records=[json.loads(z.read(f"run/rank{i}.json")) for i in range(2)]
    peaks=[]
    result=[]
    for i,r in enumerate(records):
        require(r["rank"]==i and r["backend"]=="nccl" and len(r["timings"])==12,"Expected E0.11")
        require(r["choice"]==records[0]["choice"],"Rank mismatch")
        t=r["timings"]
        for pair in t:
            peaks.append((pair["base"]["extra_bytes"],pair["optimized"]["extra_bytes"]))
        result.append(dict(rank=i,device=r["device"],torch=r["torch"],samples=len(t)))
    require(len(set(peaks))==1,"Not constant")
    a,b=peaks[0]
    c=records[0]["choice"]
    require(b-a==c["additional_padded_bytes_per_rank"] and b>a,"Retention mismatch")
    return dict(archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                ranks=result,base_increment=a,planlock_increment=b,delta=b-a,paired_deltas=len(peaks),
                policy=c)


if __name__=="__main__":
    print(json.dumps(diagnosis(sys.argv[1]),indent=2))


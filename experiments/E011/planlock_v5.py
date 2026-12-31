"""Planlock v5. Compare complete rank bundles of v4 inventories before forward."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

CODES={"PASS":0,"REGRESSION":1,"REVIEW":2,"INVALID":3}
FIELDS=("calls","input_bytes","output_bytes","max_input_bytes","max_output_bytes")
SCOPE="single use of each trainable unit, one synchronized backward"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def bundle(plans,workload):
    return {"schema":5,"workload":workload,"world":len(plans),"plans":plans}


def validate(b):
    require(isinstance(b,dict) and b.get("schema")==5,"Expected schema 5 bundle")
    n=b["world"]
    require(type(n) is int and n>=2 and isinstance(b["plans"],list) and len(b["plans"])==n,"Incomplete world")
    require(isinstance(b["workload"],str) and b["workload"].strip(),"Missing workload ID")
    counts=[]
    for rank,p in enumerate(b["plans"]):
        require(p["schema"]==4 and p["scope"]==SCOPE,"Unsupported v4 plan")
        require(isinstance(p["events"],list) and p["events"],"Empty plan")
        require([e for u in p["units"] for e in u["events"]]==p["events"],"Unit mismatch")
        c=Counter()
        for e in p["events"]:
            op,r,x,y=(e[k] for k in ("op","ranks","input_bytes","output_bytes"))
            require(isinstance(r,list) and all(type(i) is int and 0<=i<n for i in r)
                    and rank in r and len(r)==len(set(r))>=2,"Invalid membership")
            require(type(x) is int and type(y) is int and min(x,y)>0,"Invalid size")
            require((op=="AG" and y==x*len(r)) or (op=="RS" and x==y*len(r))
                    or (op=="AR" and x==y),"Invalid collective or shape")
            c[(op,tuple(r),x,y)]+=1
        counts.append(c)
    for c in counts:
        for key,k in c.items():
            require(all(counts[j][key]==k for j in key[1]),"Peers disagree")
    return counts


def metrics(values):
    return dict(zip(FIELDS,(len(values),sum(x for x,y in values),sum(y for x,y in values),
                            max((x for x,y in values),default=0),max((y for x,y in values),default=0))))


def buckets(counts):
    # Each participant sees the same collective. Use one representative per group.
    result=defaultdict(list)
    for rank,c in enumerate(counts):
        for (op,r,x,y),k in c.items():
            if rank==r[0]:
                result[op,r].extend([(x,y)]*k)
    return result


def compare(before,after):
    a,b=validate(before),validate(after)
    if before["workload"]!=after["workload"] or len(a)!=len(b):
        return dict(decision="REVIEW",reason="Different workload ID or world size")
    left,right=buckets(a),buckets(b)
    changes=[]
    growth=False
    ambiguous=False
    for op,r in sorted(set(left)|set(right)):
        old,new=left.get((op,r),[]),right.get((op,r),[])
        if Counter(old)==Counter(new):
            continue
        x,y=metrics(old),metrics(new)
        delta={k:y[k]-x[k] for k in FIELDS}
        increases=[k for k in FIELDS if delta[k]>0]
        if increases:
            growth=True
        if not new or not old or not increases:
            ambiguous=True
        changes.append(dict(op=op,ranks=list(r),before=x,after=y,delta=delta,
                            increased=increases,removed=[list(t) for t in sorted((Counter(old)-Counter(new)).elements())],
                            added=[list(t) for t in sorted((Counter(new)-Counter(old)).elements())]))
    topology={r for o,r in left}!={r for o,r in right}
    if topology:
        status,reason="REVIEW","Participant groups changed"
    elif growth:
        status,reason="REGRESSION","At least one per-group communication budget increased"
    elif ambiguous:
        status,reason="REVIEW","Changed inventory without a budget increase; verify semantics"
    else:
        status,reason="PASS","Same communication inventory"
    return dict(decision=status,reason=reason,workload=before["workload"],world=len(a),
                changes=changes,per_rank=[dict(rank=i,before=metrics([(x,y) for _,_,x,y in u.elements()]),
                after=metrics([(x,y) for _,_,x,y in v.elements()])) for i,(u,v) in enumerate(zip(a,b))])


def read(path):
    def unique(items):
        d={}
        for k,v in items:
            require(k not in d,"Duplicate JSON key")
            d[k]=v
        return d
    return json.loads(path.read_text(encoding="utf8"),object_pairs_hook=unique)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    args=parser.parse_args()
    try:
        result=compare(read(args.baseline),read(args.candidate))
    except (ValueError,TypeError,KeyError,OSError) as exc:
        result=dict(decision="INVALID",reason=str(exc))
    print(json.dumps(result,indent=2))
    return CODES[result["decision"]]


if __name__=="__main__":
    raise SystemExit(main())

"""Audit CPU TP paths and compute provisional E6 diagnostics only."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
import argparse, json, math
from e0_map import digest, read, MANIFEST, REFERENCE_SHA, build, TERMS
from e0_reference_extractor import KNOWN_AXIS_IDENTITIES, external_output
from planlock_v5 import require

ROLES=set("ColLinear RowLinear TPReplicatedLinear Attention Norm Embedding LMHead Router GroupedGEMM Dispatch Combine LossReduction OptimizerUpdate Opaque".split())
OPS=set("AllReduce ReduceScatter AllGather AllToAll Broadcast SendRecv Dispatch Combine NONE OpaqueTransition".split())


def e6(rows):
    n=len(rows)
    require(n>0 and len({digest(t) for t in rows})==n,"Empty or duplicate templates")
    a=b=c=d=total=invalid=0
    for t in rows:
        roles=[t[k+"_role"] for k in ("producer","consumer")]
        require(set(roles)<=ROLES and t["transition"] in OPS,"Outside v14 vocabulary")
        a+=t["transition"]=="OpaqueTransition"
        b+=roles.count("Opaque")==2
        c+=roles.count("Opaque")
        axes=[k for k,_ in t["tensor_signature"][0]]
        require(axes and set(axes)<=KNOWN_AXIS_IDENTITIES,"Unknown axis")
        require(all(v==1 or k=="axis_opaque" for k,v in Counter(axes).items()),"Repeated axis")
        d+=axes.count("axis_opaque")
        total+=len(axes)
        for side in ("producer","consumer"):
            for _,p in t[side+"_placement"]:
                if p.startswith("Shard("):
                    invalid+=p=="Shard(axis_opaque)"
                    require(p=="Shard(axis_opaque)" or p[6:-1] in axes,"Absent axis")
    return dict(E6a=[a,n,a>0],E6b=[b,n,10*b>n],E6c=[c,2*n,4*c>2*n],
                E6d=[d,total,10*d>total or invalid>0],invalid_shard=invalid)


def corrected(data):
    # Reclassify two enclosing module names at the actual operator boundaries.
    rows=deepcopy(data["templates"])
    replacements={("MoE","AllGather","SharedExperts"):("Norm","ColLinear","L"),
                  ("RowLinear","ReduceScatter","MoE"):("RowLinear","Opaque","2*L")}
    for (a,op,b),(x,y,term) in replacements.items():
        src,=[r for r in rows if (r["template"]["producer_role"],r["template"]["transition"],
                                  r["template"]["consumer_role"])==(a,op,b)]
        t=dict(src["template"],producer_role=x,consumer_role=y)
        dst,=[r for r in rows if r["template"]==t]
        require(src["proposed"]=="L_moe" and dst["proposed"]==
                ("L-L_moe" if term=="L" else "2*L-L_moe"),"Unexpected multiplicity")
        dst["origins"].extend(src["origins"])
        dst.update(proposed=term,in_v14=term in TERMS,review=True,
                   basis="Shared FFN input from ffn_norm, w1/w3 fork, w2 consumed by residual add")
        rows.remove(src)
    return rows


def verify_modules(pe,mode,block):
    require(block["configured"]==(69 if pe=="PE_dense" else 107),"config coverage")
    expected={"norm":"root"}
    for i in range(6):
        base=f"layers.{i}."
        for k in ["ffn_norm","attention_norm"]:
            expected[base+k]="norm"
        expected[base+"attention.wo"]="wo"
        shared=pe=="PE_moe" and i>0
        expected[base+("moe.shared_experts" if shared else "feed_forward")]="shared" if shared else "dense"
    require(set(expected)==set(block["modules"]),"Missing module")
    sp=mode=="sp"
    total=0
    errors=[]
    for name,kind in expected.items():
        row=block["modules"][name]
        normal=kind in ("root","norm")
        if sp:
            events=(["allgather"] if kind in ("root","dense","shared") else [])+([] if normal else ["reduce_scatter"])
            out="R" if kind=="root" else "S(1)"
        else:
            events=["allreduce"] if kind in ("wo","dense") else []
            out="P(sum)" if kind=="shared" else "R"
        require(row["weight"]==("R" if normal else "S(1)") and row["output"]==out,name)
        require(len(events)==len(row["events"]) and all(v.startswith("c10d::"+k)
                for k,v in zip(events,row["events"])),name)
        require(math.isfinite(row["error"]) and 0<=row["error"]<=1e-5,"Numerics")
        errors.append(row["error"])
        total+=len(events)
    return dict(modules=len(expected),calls=total,max_error=max(errors))


def analyze(root):
    data=build(read(root/"inventory.json"))
    require(data==read(root/"map.json"),"Map drift")
    result=dict(status="PROVISIONAL_REDUCED_TP",e0_closed=False,e6_computed=False,
                population_touched=False,pes={})
    for pe,block in data["pes"].items():
        rows=corrected(block) if pe=="PE_moe" else block["templates"]
        audit=[]
        for rank in [0,1]:
            run=read(root/"native"/f"rank{rank}.json")
            require(run["rank"]==rank and run["reference_sha"]==REFERENCE_SHA and
                    run["manifest_sha256"]==digest(read(MANIFEST)),"Wrong run")
            audit.append({mode:verify_modules(pe,mode,run["models"][pe][mode]) for mode in ("sp","control")})
        result["pes"][pe]=dict(native=audit,templates=rows,diagnostic=e6([r["template"] for r in rows]),
            fingerprint=digest([[r["template"],r["proposed"]] for r in rows]),
            pending_terms=sorted(set(r["proposed"] for r in rows if not r["in_v14"])))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=analyze(args.root)
    for pe,d in result["pes"].items():
        print(pe,d["diagnostic"],d["pending_terms"])
    if args.output:
        with external_output(args.output).open("x",encoding="utf8") as f:
            json.dump(result,f,ensure_ascii=False,indent=2)

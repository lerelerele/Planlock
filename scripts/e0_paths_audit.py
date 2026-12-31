"""Cross-check the six proposed merges against reduced-path evidence."""
import json, argparse
from pathlib import Path
from e0_map import digest, read, MANIFEST, REFERENCE_SHA, build
from planlock_v5 import require


def check_model(pe,m,cfg):
    arch=cfg["arquitectura"]
    L=arch["layers"]
    D=cfg["simbolos"]["D"]
    M=arch["moe_layers"]
    norms={"norm"} | {f"layers.{i}.{sub}_norm" for i in range(L) for sub in ("attention","ffn")}
    extra={f"layers.{i}.attention.kv_norm" for i in range(L)} if M else set()
    require(set(m["norms"])==norms|extra and set(m["main"])==norms,"Norm paths")
    require(all(m["norms"][n]==[D] for n in norms),"Norm width")
    require(all(m["norms"][n]==[cfg["simbolos"]["Rkv"]] for n in extra),"KV width")
    require(m["finite_norm_gradients"] and all(n==1 for n in m["calls"].values()),"Norm gradients or reuse")
    projections=set()
    for i in range(L):
        p=f"layers.{i}."
        projections.add(p+"attention.wo")
        if i<arch["dense_layers"]:
            projections.add(p+"feed_forward.w2")
        else:
            require(m["calls"][p+"moe"]==1,"Missing expert branch")
    require(len(projections)==2*L-M and m["consumers"]==dict.fromkeys(projections,"aten.add.Tensor"),
            "Residual consumer changed")
    return projections


def audit(root):
    manifest=read(MANIFEST)
    data=build(read(root/"inventory.json"))
    require(data==read(root/"map.json"),"Map drift")
    out=dict(status="REDUCED_CPU_ONLY",e0_closed=False,e6_computed=False,groups=[])
    errors=[]
    for rank in [0,1]:
        path=read(root/"paths"/f"rank{rank}.json")
        require(path["rank"]==rank and path["reference_sha"]==REFERENCE_SHA and
                path["manifest_sha256"]==digest(manifest),"Wrong input")
        endpoints=read(root/"verified-endpoints"/f"rank{rank}.json")
        require(len(endpoints)==4,"Incomplete endpoint fixture")
        for pe,cfg in manifest["pes"].items():
            m=path["models"][pe]
            projections=check_model(pe,m,cfg)
            if pe=="PE_moe":
                require(set(path["tp"])==projections,"Missing TP projection")
                for t in path["tp"].values():
                    require(t["placement"]=="S(1)" and t["shape"]==[1,8,256] and
                            len(t["events"])==1 and "reduce_scatter" in t["events"][0],"TP mismatch")
                    require(0<=t["max_error"]<1e-5,"Large projection error")
                    errors.append(t["max_error"])
            pairs=[r for r in endpoints if r["pe"]==pe]
            require([r["tied"] for r in pairs]==[False,True],"Missing alias contrast")
            require([r["ownership"] for r in pairs]==["DISTINCT_PARAMETERS","SHARED_PARAMETER"],"Ownership")
            require(pairs[0]["events"]==pairs[1]["events"] and len(pairs[0]["events"])==3,"Endpoint events")
            for r in pairs:
                require(r["reference_match"] and r["parameters"]==cfg["simbolos"]["D"]*
                        cfg["simbolos"]["V"]*(1 if r["tied"] else 2),"Alias evidence")
            if rank: continue
            for row in data["pes"][pe]["templates"]:
                if not row["review"]: continue
                t=row["template"]
                if row["proposed"]=="2*L+1":
                    require("Norm" in (t["consumer_role"],t["producer_role"]),"Unexpected norm")
                    count=len(m["main"])
                else:
                    require(pe=="PE_moe" and row["proposed"]=="2*L-L_moe" and
                            t["communication_group"]=="tp" and t["transition"]=="ReduceScatter",
                            "Unexpected merge")
                    count=len(projections)
                out["groups"].append(dict(pe=pe,formula=row["proposed"],operation=t["transition"],
                    group=t["communication_group"],logical_sites=count))
    require(len(out["groups"])==6,"Merge count")
    out.update(tp_max_abs_error=max(errors),endpoint_fixture="SAME_COUNTS_DIFFERENT_OWNERSHIP",
               shared_role_policy="HUELLA_NO_DERIVABLE_IF_SINGLE_LOGICAL_SITE_HAS_TWO_ROLES")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))

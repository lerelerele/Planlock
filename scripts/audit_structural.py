"""Offline checks for the packaged E0 inventory and controlled FSDP pairs."""
import argparse
from copy import deepcopy
from collections import Counter
import json
from pathlib import Path
from planlock_structural import check, select
from planlock_v5 import read, require
from e0_map import build, SUFFIX


def audit(root):
    inv = read(root/"inventory.json")
    data = build(inv)
    require(data == read(root/"map.json"),"Invalid map")
    for key in inv:
        if key.endswith(SUFFIX):
            inv[key].reverse()
    for pe,d in build(inv)["pes"].items():
        require(d["fingerprint"] == data["pes"][pe]["fingerprint"],"Unstable map")
    inv["pipeline"+SUFFIX].pop()
    try:
        build(inv)
    except ValueError:
        pass
    else:
        raise ValueError("Missing pipeline accepted")
    stats = Counter()
    for folder,old,new in [("pairs","retain","reshard"),("v6","base","candidate")]:
        for world in (2,4):
            for i in range(12):
                p=root/folder/f"n{world}"/str(i)
                a,b = (read(p/(name+".json")) for name in (old,new))
                require(check(a,b)["decision"]=="REGRESSION","Regression missed")
                stats["regressions"]+=1
                clone=deepcopy(a)
                mapping={}
                for rank in clone["plans"]:
                    for pos,u in enumerate(rank["units"]):
                        if u["path"]!="<root>":
                            name=f"renamed.{999-pos}"
                            mapping[name]=u["path"]
                            u["path"]=name
                require(check(a,clone)["decision"]=="PASS","Rename triggered")
                stats["rename_pairs"]+=1
                for frac in [1,2,3]:
                    budget=sum(u["events"][0]["output_bytes"] for u in a["plans"][0]["units"])*frac//4
                    x,y = (select(model,budget)["reshard_after_forward"] for model in (a,clone))
                    require(list(x)==[mapping.get(k,k) for k in y],"Unstable selection")
                    stats["rename_budgets"]+=1
    return dict(stats, fingerprints={k:v["fingerprint"] for k,v in data["pes"].items()})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(audit(parser.parse_args().root),indent=2))

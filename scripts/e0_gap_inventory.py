"""Inventory remaining E0 blockers from the E0.10 synthetic archive only."""
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile


def inventory(path):
    with zipfile.ZipFile(path) as archive:
        def read(name):
            return json.loads(archive.read(name))
        candidate=read("candidate03.json")
        if candidate["population_touched"] or candidate["e0_closed"] or candidate["e6_computed"]:
            raise ValueError("Expected the provisional pre-study archive")
        vocab=read("vocab-report.json")
        groups,unresolved=Counter(),Counter()
        for i in range(8):
            row=read(f"vocab4/rank{i}.json")
            if row["rank"]!=i or set(row["runs"])!={"1","2","3"}:
                raise ValueError("Missing or repeated rank")
            for step in row["runs"].values():
                for e in step["events"]:
                    groups[e["group"]]+=1
                    if e["group"]=="unresolved":
                        unresolved[e["op"]]+=1
        if sum(groups.values())!=vocab["recorded"] or dict(groups)!=vocab["groups"]:
            raise ValueError("Inconsistent totals")
        pending={}
        for name,record in candidate["pes"].items():
            pending[name]=[dict(multiplicity=t["proposed"], **{key:t["template"][key] for key in
                ("communication_group","producer_role","transition","consumer_role")})
                for t in record["templates"] if t["proposed"] in record["pending_terms"]]
        return dict(e0_closed=False,e6_computed=False,population_touched=False,
                    groups=dict(groups),unresolved_operators=dict(unresolved),
                    checked_forward_events=vocab["checked_forward_events"],
                    full_native_topology=vocab["full_native_topology"],pending=pending)


if __name__=="__main__":
    print(json.dumps(inventory(Path(sys.argv[1])),indent=2))

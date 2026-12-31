"""Recheck decisions, affected paths, measured inventories and numerical checks."""
import argparse
from collections import Counter
import json
from pathlib import Path
from planlock_v5 import read, compare, require
from planlock_v6 import diagnose
from v5_audit import measured, audit as prior_audit


def audit(root):
    stats = Counter()
    for n in (2,4):
        folder = root/"v6"/f"n{n}"
        config = read(folder/"params.json")
        require(config["world"] == n and config["count"] == len(read(folder/"cases.json")) == 12, "case count")
        for i in range(12):
            path = folder/str(i)
            plans, traces = [], []
            for name in ("base","candidate"):
                plan = read(path/f"{name}.json")
                require(plan["world"] == n and plan["plans"] == [read(path/f"{name}-{j}.json") for j in range(n)], "prior")
                plans.append(plan)
                records = [read(path/f"{name}-{j}-observed.json") for j in range(n)]
                trace = measured(plan,records)
                require(compare(plan,trace)["decision"] == "PASS", "capture")
                traces.append(trace)
                stats["events"] += sum(len(r["events"]) for r in records)
            for j in range(n):
                require(read(path/f"numeric-{j}.json") == dict(output_equal=True,grad_equal=True), "numerics")
            decision = diagnose(*plans)
            require(decision == read(path/"decision.json") and decision["decision"] == "REGRESSION", "decision")
            observed = compare(*traces)
            require(all(decision[k] == v for k,v in observed.items()), "trace mismatch")
            expected = ({"0"}, {"1","<root>"}, {"0","1","<root>"})[i%3]
            require({u["path"] for u in decision["units"]} == expected, "paths")
            suggestions = decision["suggestions"]
            require(len(suggestions) == (2 if i%3 == 2 else 1), "advice count")
            if "0" in expected:
                require(suggestions[0]["path"] == "0" and suggestions[0]["try_reshard_after_forward"] is False, "advice")
            if "1" in expected:
                require("try_action" in suggestions[-1], "wrapping advice")
            for rank in observed["per_rank"]:
                for key in ("calls","input_bytes","output_bytes"):
                    change = rank["after"][key] - rank["before"][key]
                    require(change == sum(u["delta_per_rank"][key] for u in decision["units"]), "attribution")
                    if key == "input_bytes":
                        require(change == suggestions[0].get("saved_input_bytes_per_rank",0), "savings")
                    stats["additional_"+key] += change
            stats[("reshard","split","combined")[i%3]] += 1
            stats["rank_pairs"] += n
    return dict(previous=prior_audit(root),v6=dict(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    print(json.dumps(audit(parser.parse_args().root),indent=2))

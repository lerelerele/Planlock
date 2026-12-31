"""Explain pre-forward inventory changes at FSDP unit boundaries."""
import argparse
import json
from pathlib import Path
from planlock_v5 import CODES, compare, read, require, metrics, FIELDS


def index(plan):
    units = {}
    for unit in plan["units"]:
        path = unit["path"]
        require(isinstance(path, str) and path.strip() and path not in units, "Ambiguous unit path")
        require(type(unit["parameters"]) is int and unit["parameters"] > 0, "Invalid parameter count")
        require(type(unit["reshard"]) is bool, "Invalid reshard flag")
        events = unit["events"]
        ops = [e["op"] for e in events]
        expected = ["AG"] * (1 + unit["reshard"]) + ["RS"]
        require(ops in (expected, expected + ["AR"]), "Unexpected unit operations")
        ag = events[0]
        rs = events[len(expected)-1]
        require(events[len(expected)-2] == ag and ag["ranks"] == rs["ranks"]
                and ag["input_bytes"] == rs["output_bytes"], "Inconsistent unit buffers")
        if ops[-1] == "AR":
            require(events[-1]["input_bytes"] == ag["input_bytes"], "Inconsistent replica buffer")
        units[path] = unit
    return units


def signature(unit):
    return (unit["parameters"], unit["reshard"],
            [(e["op"],len(e["ranks"]),e["input_bytes"],e["output_bytes"]) for e in unit["events"]])


def checked_units(bundle):
    ranks = [index(p) for p in bundle["plans"]]
    first = ranks[0]
    for rank in ranks:
        require(rank.keys() == first.keys(), "Unit paths differ between ranks")
        for path, unit in rank.items():
            require(signature(unit) == signature(first[path]), "Inconsistent unit across ranks")
    for rank in ranks:
        for path, unit in rank.items():
            for i, event in enumerate(unit["events"]):
                require(all(ranks[j][path]["events"][i] == event for j in event["ranks"]),
                        "Unit membership mismatch")
    return first


def totals(unit):
    return metrics([(e["input_bytes"], e["output_bytes"]) for e in unit["events"]] if unit else [])


def diagnose(base, candidate):
    report = compare(base, candidate)
    left, right = checked_units(base), checked_units(candidate)
    if "per_rank" not in report or report["reason"] == "Participant groups changed":
        return report
    changes = []
    advice = []
    regroup = left.keys() != right.keys()
    for path in sorted(left.keys() | right.keys()):
        old, new = left.get(path), right.get(path)
        if old == new:
            continue
        a, b = totals(old), totals(new)
        delta = {k:b[k]-a[k] for k in FIELDS}
        kind = "added" if not old else "removed" if not new else "changed"
        if old and new:
            if old["parameters"] != new["parameters"]:
                regroup = True
            if (not old["reshard"] and new["reshard"] and old["parameters"] == new["parameters"]
                    and old["events"] == new["events"][1:]):
                kind = "extra_all_gather"
                advice.append(dict(path=path, try_reshard_after_forward=False,
                                   saved_input_bytes_per_rank=delta["input_bytes"],
                                   saved_calls_per_rank=1, check="Available memory for retained parameters"))
        changes.append(dict(path=path, kind=kind, delta_per_rank=delta))
    if changes and report["decision"] == "PASS":
        report.update(decision="REVIEW", reason="Unit mapping changed despite equal inventory")
    if regroup and report["decision"] == "REGRESSION":
        advice.append(dict(try_action="Compare baseline wrapping boundaries on the same model",
                           check="Validate parameter ownership, buffer peaks and numerical equivalence"))
    report.update(units=changes, suggestions=advice)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = diagnose(read(args.baseline), read(args.candidate))
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        result = dict(decision="INVALID", reason=str(exc))
    print(json.dumps(result, indent=2))
    raise SystemExit(CODES[result["decision"]])

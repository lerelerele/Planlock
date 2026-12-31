"""Name-independent FSDP inventory comparison with stable registration order."""
import argparse
import json
from pathlib import Path
from planlock_v5 import compare, read, require, CODES
from planlock_v6 import checked_units, diagnose
from v11_ties import sequential_ties


def ordered(bundle):
    checked_units(bundle)
    order = [u["path"] for u in bundle["plans"][0]["units"]]
    require(all([u["path"] for u in p["units"]] == order for p in bundle["plans"]),
            "Registration order differs between ranks")
    return order


def select(bundle, budget):
    ordered(bundle)
    return sequential_ties(bundle, budget)


def check(before, after):
    result = compare(before, after)
    left, right = ordered(before), ordered(after)
    if result["decision"] != "PASS" or left == right:
        return diagnose(before, after)
    # A name alone is not a communication feature. Preserve moves of existing paths.
    if len(left) != len(right) or any(a != b and (a in right or b in left or
            "<root>" in (a,b)) for a,b in zip(left,right)):
        return diagnose(before, after)
    for old, new in zip(before["plans"], after["plans"]):
        for a,b in zip(old["units"],new["units"]):
            if any(a[k] != b[k] for k in ("parameters","reshard","events")):
                return diagnose(before, after)
    return dict(result, reason="Same ordered FSDP inventory ignoring paths",
                renamed=[dict(before=a,after=b) for a,b in zip(left,right) if a!=b],
                units=[], suggestions=[])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("candidate",type=Path)
    args = parser.parse_args()
    try:
        result = check(read(args.baseline), read(args.candidate))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        result = dict(decision="INVALID",reason=str(exc))
    print(json.dumps(result, indent=2))
    raise SystemExit(CODES[result["decision"]])

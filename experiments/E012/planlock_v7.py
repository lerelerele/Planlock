"""Exact selection of additional FSDP units to retain under a per-rank allowance."""
import argparse
import json
from pathlib import Path
from planlock_v5 import read, validate, require
from planlock_v6 import checked_units


def optimize(plan, budget, state_limit=50000):
    require(type(budget) is int and budget >= 0, "Expected a nonnegative byte allowance")
    require(type(state_limit) is int and state_limit > 0, "Invalid state limit")
    validate(plan)
    units = checked_units(plan)
    # A state holds saved input bytes, saved calls and a deterministic set of paths.
    states = {0: (0, 0, ())}
    for path, unit in sorted(units.items()):
        if not unit["reshard"]:
            continue
        ag = unit["events"][0]
        updated = states.copy()
        for used, (saved, calls, paths) in states.items():
            cost = used + ag["output_bytes"]
            if cost > budget:
                continue
            choice = (saved + ag["input_bytes"], calls + 1, paths + (path,))
            if cost not in updated or choice[:2] > updated[cost][:2]:
                updated[cost] = choice
            require(len(updated) <= state_limit, "Exact search state limit exceeded")
        states = updated
    used = max(states, key=lambda k: (*states[k][:2], -k))
    saved, calls, paths = states[used]
    return dict(workload=plan["workload"], world=plan["world"],
                budget_per_rank=budget, additional_padded_bytes_per_rank=used,
                saved_input_bytes_per_rank=saved, saved_calls_per_rank=calls,
                reshard_after_forward={path:False for path in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline",type=Path)
    parser.add_argument("--budget",type=int,required=True,help="Additional padded parameter bytes per rank")
    args = parser.parse_args()
    try:
        print(json.dumps(optimize(read(args.baseline),args.budget),indent=2))
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))

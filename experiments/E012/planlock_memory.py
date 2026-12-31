"""Retention schedules for the sequential E0.11 fixture, selected by measured peak."""
from planlock_v5 import require
from planlock_v6 import checked_units, signature
from planlock_v7 import optimize


def proposals(spec):
    # The V7 byte allowance bounds *retention*, not the peak of a training step.
    units = checked_units(spec)
    paths = [k for k,u in units.items() if u["reshard"]]
    require(paths == [f"layers.{i}" for i in range(10)], "Expected E0.11 execution order")
    sizes = {k: units[k]["events"][0]["output_bytes"] for k in paths}
    budget = sum(sizes.values()) // 2
    decision = optimize(spec, budget)
    early = list(decision["reshard_after_forward"])
    require(len(early) == 5, "Unsupported model dimensions")
    # Limit the change to exact ties. These consecutive MoE blocks are
    # interchangeable for this byte/call objective, but not for lifetimes.
    tail = paths[-len(early):]
    require(all(signature(units[k]) == signature(units[tail[0]]) for k in tail + early),
            "No equal-cost suffix")
    def policy(keep, replay):
        require(sum(sizes[p] for p in keep) <= budget, "Retention allowance exceeded")
        return dict(keep=keep, recompute=paths[:replay],
                    retained_bytes=sum(sizes[p] for p in keep),
                    saved_input_bytes=sum(units[p]["events"][0]["input_bytes"] for p in keep),
                    saved_calls=len(keep))
    return dict(base=policy([],0), legacy=policy(early,0),
                compact=policy(tail,7), light=policy(tail[-2:],0))


def exceeds(reference, trial, gpu):
    """Check each rank and run separately. No averaging, no tolerances."""
    fields = ["increment"]
    if gpu:
        fields.extend(["peak_allocated", "startup_allocated"])
    elif "peak_tracked" in reference:
        fields.append("peak_tracked")
    failed = []
    for field in fields:
        a, b = reference[field], trial[field]
        require(type(a) is int and type(b) is int and a > 0 and b > 0, "Invalid peak")
        if b > a:
            failed.append(field)
    return failed


def choose(results):
    """Keep maximal call savings within the measured baseline or revert to base."""
    valid = [k for k in ("compact","light") if k in results and not results[k]["overruns"]]
    if not valid:
        return "base"
    return max(valid, key=lambda k: (results[k]["policy"]["saved_input_bytes"],
                                     results[k]["policy"]["saved_calls"],
                                     -results[k]["max_increment"]))


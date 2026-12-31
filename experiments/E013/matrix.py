"""E0.13 ablation matrix for the E0.12 synthetic training workload."""
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"E012"))
from planlock_v5 import require
from planlock_v6 import checked_units
from planlock_memory import proposals

LABELS = {
    "base":"Control", "early":"Manual inicial", "late":"Manual final",
    "replay":"Solo recálculo", "compact":"Compacta", "light":"Ligera",
    "torch_match":"PyTorch manual equivalente", "mixed":"Bloques de distinto tamaño"
}


def matrix(spec, sweep):
    units=checked_units(spec)
    budget=sum(u["events"][0]["output_bytes"] for u in units.values() if u["reshard"])//2
    def manual(kept, count):
        names=[f"layers.{i}" for i in kept]
        calls=[units[n]["events"][0] for n in names]
        cost=sum(c["output_bytes"] for c in calls)
        require(cost<=budget,"Budget")
        return dict(keep=names,recompute=[f"layers.{i}" for i in range(count)],
                    retained_bytes=cost,saved_input_bytes=sum(c["input_bytes"] for c in calls),
                    saved_calls=len(calls))
    tail=range(5,10)
    p=proposals(spec)
    result=dict(base=manual([],0), early=manual(range(1,6),0),late=manual(tail,0),
                replay=manual([],7),compact=p["compact"],light=p["light"],
                torch_match=manual(tail,7))
    require(result["torch_match"]==p["compact"] and result["early"]==p["legacy"],"Fixture drift")
    if sweep:
        # Keep the amount of retained memory fixed across the replay sweep.
        for n in range(1,7):
            result[f"tail_r{n}"]=manual(tail,n)
        result["mixed"]=manual([0,7,8,9],0)
    return result


def configuration(spec,gpu,sweep,rounds,seed):
    require(rounds in (1,2,4) and (not gpu or rounds>=2),"Rounds")
    policies=matrix(spec,sweep)
    rng=random.Random(seed)
    orders=[]
    for i in range(rounds):
        if i%2:
            orders.append(orders[-1][::-1])
        else:
            keys=list(policies)
            rng.shuffle(keys)
            orders.append(keys)
    return dict(schema="E0.13",gpu=gpu,counter="cuda" if gpu else "storage",
                width=512,plans=policies,orders=orders,seed=seed,sweep=sweep,
                warm=8 if gpu else 2,steps=12 if gpu else 5)

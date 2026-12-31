"""Offline alternative: break equal-value ties using registration order for sequential models.
This is not used in the recorded v11 Kaggle runs. Registration order need not match
execution order for arbitrary PyTorch models.
"""
from copy import deepcopy
from planlock_v7 import optimize


def sequential_ties(bundle,budget):
    mapped=dict(bundle,plans=[deepcopy(p) for p in bundle["plans"]])
    paths=[unit["path"] for unit in mapped["plans"][0]["units"]]
    if len(set(paths))!=len(paths):
        raise ValueError("Ambiguous unit path")
    ids={path:f"{i:09d}" for i,path in enumerate(paths)}
    for plan in mapped["plans"]:
        for unit in plan["units"]:
            unit["path"]=ids[unit["path"]]
    decision=optimize(mapped,budget)
    decision["reshard_after_forward"]={paths[int(key)]:v for key,v in decision["reshard_after_forward"].items()}
    return decision

"""E0.14 workload and protocol. No accelerator imports required to audit."""
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "E013"))
from matrix import matrix, require
from planlock_v6 import checked_units
from audit_memory import read
from planlock_v4 import write

MIB = 2**20
VERSION = "E0.14.1"
MANUAL = ("base", "early", "late", "replay", "compact", "light")
SOURCES = {
    "E012": "bench.py training.py fixture.py v10_models.py audit_memory.py planlock_memory.py planlock_v4.py planlock_v5.py planlock_v6.py planlock_v7.py",
    "E013": "matrix.py report13.py",
    "E014": "protocol.py machine.py measure.py calibrate.py",
}


def stamp(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def code_id():
    return stamp({folder+"/"+f: (HERE.parent/folder/f).read_text(encoding="utf-8-sig").replace("\r\n","\n").rstrip()
                  for folder,files in SOURCES.items() for f in files.split()})


def policies(spec):
    full = matrix(spec, True)
    units = checked_units(spec)
    budget = sum(u["events"][0]["output_bytes"] for u in units.values() if u["reshard"])//2
    # Include the manual anchors. Intermediate schedules are exploratory candidates.
    result = {key:full[key] for key in MANUAL}
    result["tail_r6"] = full["tail_r6"]
    for count,recompute in ((1,0),(3,1),(4,3)):
        keep = [f"layers.{j}" for j in range(10-count,10)]
        events = [units[n]["events"][0] for n in keep]
        cost = sum(e["output_bytes"] for e in events)
        require(cost <= budget,"Retention limit")
        result[f"k{count}_r{recompute}"] = dict(keep=keep,recompute=[f"layers.{i}" for i in range(recompute)],
            retained_bytes=cost,saved_input_bytes=sum(e["input_bytes"] for e in events),saved_calls=count)
    require(len({(tuple(v["keep"]),tuple(v["recompute"])) for v in result.values()})==len(result),"Duplicate schedule")
    return result


def setup(spec,hw,rounds=2):
    require(rounds in (1,2) and (not hw["gpu"] or rounds==2),"Invalid number of rounds")
    options=policies(spec)
    order=list(options)
    random.Random(140014).shuffle(order)
    gpu=hw["gpu"]
    return dict(schema=VERSION,gpu=gpu,counter="cuda" if gpu else "storage",width=512,
                plans=options,warm=5 if gpu else 2,steps=6 if gpu else 5,
                schedule=[dict(rep=14+i,order=order if i==0 else order[::-1]) for i in range(rounds)],
                fingerprint=stamp(dict(hardware=hw,spec=spec,code=code_id(),rounds=rounds)))

"""Reproduce the selection without inference. Optional trace analysis remains separate."""
from pathlib import Path
import argparse
from run20 import read, write, require
from audit20 import audit
from routing20 import analyze


def certify(ref,folder,save=False,trace=False):
    decision=audit(folder,read(ref))
    files={"decision.json":decision}
    if trace:
        files["expertos.json"]=analyze(folder)
    if save:
        require(all(not (folder/name).exists() for name in files),"La evaluación ya existe")
        for name,value in files.items():
            write(folder/name,value)
    for name,value in files.items():
        require(value==read(folder/name),"No coincide el resultado de "+name)
    return decision


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path,help="selection.json de E019/120b")
    p.add_argument("folder",type=Path)
    p.add_argument("--save",action="store_true")
    p.add_argument("--trace",action="store_true")
    a=p.parse_args()
    result=certify(a.reference,a.folder,a.save,a.trace)
    for group,item in result["groups"].items():
        print(group, "lecturas",round(item["read_bytes"]["paired_pct"],2),"% de reducción · primer texto",
              round(item["first_visible_ms"]["paired_pct"],2),"% de reducción · salidas iguales",item["exact"])
    print("Reutilizar el prefijo",result["enable_reuse"])

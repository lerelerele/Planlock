"""Populate a cache from isolated two-rank trials. Validate before reusing."""
import argparse
import time
from pathlib import Path
from protocol import read, write, require, setup
from machine import hardware, inventory
from measure import run_trial


def calibrate(out,cpu,rounds):
    start=time.perf_counter()
    from fixture import plan,Body
    from v10_models import Decoder
    spec=plan(Body(Decoder("deepseek",512,10)))
    hw=hardware(not cpu)
    cfg=setup(spec,hw,rounds)
    if out.exists():
        require((out/"complete.json").is_file(),"Hay datos parciales. Conserva el diagnóstico y usa otro destino.")
        require(read(out/"config.json")==cfg and read(out/"hardware.json")==hw and read(out/"plan.json")==spec,
                "Cambio de software, equipo o carga. Recalibra en otra carpeta.")
        from audit14 import load_calibration
        load_calibration(out)
        print("Calibración válida. Se han reutilizado los registros.")
        return
    out.mkdir(parents=True)
    write(out/"config.json",cfg)
    write(out/"plan.json",spec)
    write(out/"hardware.json",hw)
    write(out/"inventory.json",inventory())
    for item in cfg["schedule"]:
        for index,key in enumerate(item["order"]):
            print(f"Ronda {item['rep']-13}/{rounds} · {index+1}/{len(item['order'])} · {key}",flush=True)
            run_trial(out,cfg,key,item["rep"])
    from audit14 import finish
    finish(out,time.perf_counter()-start)
    print("Calibración terminada y auditada.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--rounds",type=int,default=2)
    a=p.parse_args()
    calibrate(a.out.resolve(),a.cpu,a.rounds)

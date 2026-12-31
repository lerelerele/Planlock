"""Repeat the chosen placement first, then the engine default, on new inputs."""
import argparse
from pathlib import Path
from inventory19 import MODEL, read, require, write
from native19 import config, trial, local_gguf
from report19 import frozen, validate


def verify(exe,screen,out):
    info=read(screen/"config.json")["info"]
    path,manifest,blob=local_gguf(MODEL)
    lock=frozen(screen)
    require(manifest==info["manifest"] and info["blob"]==blob and
            config(exe,info)==lock["runtime"],"Se han cambiado los pesos o el motor")
    out.mkdir(parents=True)
    write(out/"locked.json",lock)
    for k in lock["keys"]:
        row=trial(exe,path,k,lock["inputs"],out/f"{k}.json",info)
        require(not row.get("stopped"),"Margen insuficiente")
    result=validate(screen,out)
    write(out/"validated.json",result)
    print("Opción provisional",result["selected"],"· ganancias de tiempo",result["gains_pct"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",type=Path)
    p.add_argument("screen",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    verify(args.engine.resolve(),args.screen,args.out)

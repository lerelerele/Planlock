"""Test the selected key without file mapping. Don't mix these samples with the selection."""
import argparse
from pathlib import Path
from inventory19 import GIB, MODEL, local_gguf, read, require, write
from native19 import config, trial
from report19 import check, same_output, validate


def compare(root):
    screen,holdout=root/"qwen",root/"check"
    cfg=read(screen/"config.json")
    key=validate(screen,holdout)["selected"]
    disk=read(holdout/f"{key}.json")
    plain=read(root/"direct"/f"{key}.json")
    require(disk.get("mode","mmap")=="mmap" and plain.get("mode")=="none","Modo de carga distinto")
    inputs=read(holdout/"locked.json")["inputs"]
    first,second=[check(cfg,key,rec,inputs) for rec in (disk,plain)]
    require(first["valid"] and second["valid"],"Comparación incompleta")
    require(same_output(disk,plain),"No coinciden las respuestas")
    return dict(selected=key,mapped=first,unmapped=second,
                extra_ram_free_gib=(second["min_ram_free"]-first["min_ram_free"])/GIB,
                wall_gain_pct=100*(1-second["wall_ms"]/first["wall_ms"]))


def run(exe,root):
    cfg=read(root/"qwen"/"config.json")
    info=cfg["info"]
    path,manifest,blob=local_gguf(MODEL)
    require(manifest==info["manifest"] and info["blob"]==blob and
            config(exe,info)==cfg["runtime"],"Se han cambiado los pesos o el motor")
    key=validate(root/"qwen",root/"check")["selected"]
    inputs=read(root/"check"/"locked.json")["inputs"]
    out=root/"direct"
    out.mkdir()
    trial(exe,path,key,inputs,out/f"{key}.json",info,mode="none")
    result=compare(root)
    write(out/"result.json",result)
    print("RAM adicional libre",round(result["extra_ram_free_gib"],3),"GiB")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    folder=p.parse_args().folder.resolve()
    run(folder/"engine"/"llama-server.exe",folder)

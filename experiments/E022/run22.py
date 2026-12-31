"""Two complementary token schedules, followed by two fixed, untraced chat sessions."""
from pathlib import Path
import argparse
import os
import re
import sys
import time
from contextlib import contextmanager
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"E021"))
from run21 import (PROFILE,PROFILES,CASES,GROUPS,Monitor,reference,validate_engine,wait_ready,
                   budget,fits_again,identity,runtime,identify,options,serve,observe,check_flags,
                   check_cache,resources,safe,require,steps,digest,normalize,task,generate,chat,
                   write,read,GIB)
from audit21 import verify,verify_repeat
from chat21 import chat_only

LIBRARY="e9a349c38ac2ba1d4411269f10d107aa8b68be78acfd786ef39c80b4e3903c76"
SESSIONS={"cross":("abba","baab"),"fixed":("stock","stream")}
IO={"stock":0,"stream":1,"abba":2,"baab":3}
FIELDS="step async us service wait pieces fast earlier reorder hot mixed ok".split()
EVENT=re.compile("Planlock22 "+" ".join(f+r"=(\d+)" for f in FIELDS))
ITEMS={"cross":GROUPS["check"],"fixed":tuple(("cal",i) for i in range(4))}


def switch(name,i):
    if name=="abba":
        return int(i%4 in (1,2))
    if name=="baab":
        return int(i%4 in (0,3))
    return IO[name]


@contextmanager
def settings(name):
    old=os.environ.get("PLANLOCK_IO")
    try:
        os.environ["PLANLOCK_IO"]=str(IO[name])
        with options("plan", name in SESSIONS["cross"]):
            yield
    finally:
        if old is None:
            os.environ.pop("PLANLOCK_IO",None)
        else:
            os.environ["PLANLOCK_IO"]=old


def flags(log,name):
    check_flags(log,"plan",name in SESSIONS["cross"])
    text=log.read_text(encoding="utf-8",errors="replace")
    found=re.findall(r"Planlock22 io=(\d+)",text)
    require(found and set(found)=={str(IO[name])},"Modo de lectura incorrecto")
    require("8 threads, 32 pinned slots of 2 MiB" in text,"Cambió la cola de lecturas")


def parse(log,start,n):
    with log.open("rb") as f:
        f.seek(start)
        matches=EVENT.findall(f.read().decode("utf-8",errors="replace"))
    require(len(matches)==n,f"Se esperaban {n} pasos y se obtuvieron {len(matches)}")
    return [dict(zip(FIELDS,map(int,row),strict=True)) for row in matches]


def guard(event,name,j):
    e=event
    require(all(type(e[f])==int and e[f]>=0 for f in FIELDS),"Valor de contador inválido")
    require(e["ok"]==1 and e["step"]==j and e["async"]==switch(name,j),"Paso fuera de secuencia")
    require(0<e["us"] and e["wait"]<=e["service"]<=e["us"]+40,"Relojes incoherentes")
    require(e["reorder"]<=e["fast"]<=e["pieces"] and e["earlier"]<=e["pieces"]
            and e["mixed"]<=e["hot"]<=36 and e["pieces"]<=36*36,"Tamaño de cola no válido")
    if not e["async"]:
        require(not (e["fast"] or e["hot"] or e["reorder"]),"Se activó la variante en un control")


def previous(data):
    ref=data/"E019"/"120b"/"selection.json"
    old=data/"E021"
    chat_only(verify(ref,old),verify_repeat(ref,old))
    return read(old/"check-plan.json")


def run(data,out,engine,group,name,library=LIBRARY,wait=180):
    prior=previous(data)
    original,path,ref,b,m=reference(data/"E019")
    validate_engine(original.parent,engine,"plan",library)
    exe=engine/"llama-server.exe"
    require(runtime(exe,identify(data/"E019"/"120b")[1])==ref["runtime"],"Cambió el entorno")
    before=wait_ready(PROFILE,wait)
    require(fits_again(PROFILE,budget(before),b,m) and identity(before[0])==ref["hardware"],
            "Memoria insuficiente para el ensayo")
    out.mkdir(exist_ok=True,parents=True)
    log=out/(name+".log")
    dest=out/(name+".json")
    require(not log.exists() and not dest.exists(),"Usa otra carpeta para repetir")
    monitor=Monitor()
    result=dict(group=group,mode=name,profile=PROFILE,runtime=ref["runtime"],hardware=ref["hardware"],
                library=library,before=before,rows=[])
    print(time.strftime("%H:%M:%S"),name,"cargando",flush=True)
    cursor=0
    with settings(name),serve(exe,path,PROFILES[PROFILE],log,monitor=monitor,startup_timeout=360) as (url,load):
        result.update(load_ms=load,cache=observe(log),ready=resources())
        flags(log,name)
        check_cache(PROFILE,result["cache"])
        require(result["cache"]==prior["cache"] and safe(result["ready"]),"Cambió la memoria del motor")
        print(time.strftime("%H:%M:%S"),name,f"listo {load/1000:.2f} s",flush=True)
        for i,item in enumerate(ITEMS[group]):
            question,exp=task(item)
            offset=log.stat().st_size
            if type(item)==int:
                raw,answer=monitor.measure(generate,url,item)
                row=dict(generated=raw["tokens"],decode_ms=raw["eval_ms"],prompt_tokens=raw["prompt_tokens"],
                         cached_tokens=raw["cached"],evaluated_tokens=raw["prompt_tokens"],finish="limit",
                         first_visible_ms=raw["ttft_ms"],kind="completion",correct=digest(answer)==exp)
            else:
                raw,answer=monitor.measure(lambda:chat(url,question,reuse_prefix=True))
                row=dict(raw,kind="chat",correct=normalize(answer)==normalize(exp))
            row.update(index=i,question=digest(question),answer=digest(answer),canonical=digest(normalize(answer)),
                       state=resources(),**{k:raw[k] for k in ("wall_ms","read_bytes","read_ops","prompt_ms")})
            n=row["generated"]-1
            require(n>0 and row["decode_ms"]>0 and row["correct"],"Salida incompleta o distinta de la esperada")
            extra=""
            if group=="cross":
                row["steps"]=steps(log,offset,n,"plan")
                row["events"]=parse(log,offset,n)
                for j,e in enumerate(row["events"],cursor):
                    guard(e,name,j)
                cursor+=n
                old=prior["rows"][i]
                require(all(row[k]==old[k] for k in ("answer","generated","steps","cached_tokens","prompt_tokens")),
                        "Diferencia con los resultados de E0.21")
                extra=f" · bloques en paralelo {sum(e['fast'] for e in row['events'])}"
            result["rows"].append(row)
            print(time.strftime("%H:%M:%S"),name,i,f"OK · {n} pasos · {1000*n/row['decode_ms']:.3f} pasos/s"
                  f" · lecturas {row['read_bytes']/1e9:.2f} GB · total {row['wall_ms']/1000:.2f} s"
                  f" · RAM libre {row['state']['ram_free']/GIB:.2f} GiB"+extra,flush=True)
            require(safe(row["state"]) and not monitor.reason,"Prueba fuera de margen")
        text=log.read_text(encoding="utf-8",errors="replace")
        require("read failed" not in text and "disabled after a failed read" not in text,
                "Fallo en la lectura directa")
        if group=="fixed":
            require("Planlock21 step" not in text and "Planlock22 step" not in text,"Medición con trazas")
    result["monitor"]=monitor.summary
    require(not monitor.reason,"Prueba interrumpida")
    write(dest,result)
    print(name,"fin",monitor.summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("engine",type=Path)
    p.add_argument("group",choices=list(SESSIONS))
    p.add_argument("--only",choices=list(IO))
    p.add_argument("--wait",type=int,default=180)
    p.add_argument("--library",default=LIBRARY,type=str.lower)
    a=p.parse_args()
    for name in ((a.only,) if a.only else SESSIONS[a.group]):
        require(name in SESSIONS[a.group],"Grupo incompatible")
        run(a.data.resolve(),a.out.resolve(),a.engine.resolve(),a.group,name,a.library,a.wait)
        time.sleep(3)

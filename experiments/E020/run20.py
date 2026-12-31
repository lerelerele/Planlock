"""Paired, single-turn GPT-OSS 120B requests. Run only the public fixtures through the tracer."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"E019"))
from audit19 import identity
from bench19 import safe
from gpt120 import (PROFILES, QUESTION, check_cache, fits_again, identify, observe,
                    runtime, wait_ready, compare)
from inventory19 import GIB, read, require, resources, write
from monitor19 import Monitor
from native19 import chat, serve
from placement import budget

PROFILE = "intermedio"
# No dialogue history. The held-out group has different subjects and wording.
CASES = {
    "cal": (
        (QUESTION, "55"),
        ("Calcula 7 por 8. Devuelve únicamente el número.", "56"),
        ("¿Cuál es la capital de Italia? Contesta con una sola palabra.", "Roma"),
        ("Escribe en minúsculas la última letra de la palabra planeta, sin dar explicaciones.", "a"),
    ),
    "check": (
        ("Di en una sola palabra el color del cielo despejado durante el día.", "azul"),
        ("Traduce al español la palabra inglesa cat. Devuelve solo la traducción en minúsculas.", "gato"),
        ("En notación decimal, ¿qué número sigue al 198? Solo el número.", "199"),
        ("Python 3. Indica solo el valor numérico que devuelve len([10, 20, 30]).", "3"),
    ),
}
ORDER = {"cal":("base","reuse"), "check":("reuse","base")}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def normalize(text):
    return text.strip().rstrip(".").casefold()


def reference(root):
    folder = root/"120b"
    report = read(folder/"selection.json")
    require(report == compare(folder,report["order"]), "Cambió la calibración E0.19")
    row = report["results"][PROFILE]
    before = budget(read(folder/(PROFILE+".json"))["before"])
    path, info = identify(folder)
    exe = root/"engine"/"llama-server.exe"
    require(runtime(exe,info) == report["runtime"], "Motor o modelo sin validar")
    return exe, path, report, before, row["monitor"]


def trial(root, out, group, policy, wait=0):
    exe, path, report, initial, minimum = reference(root)
    samples = wait_ready(PROFILE,wait)
    b = budget(samples)
    require(fits_again(PROFILE,b,initial,minimum) and identity(samples[0])==report["hardware"],
            "Sin margen para repetir el perfil intermedio")
    out.mkdir(exist_ok=True,parents=True)
    tag = group+"-"+policy
    log = out/(tag+".log")
    trace = out/(tag+".mct") if group=="cal" else None
    require(not (out/(tag+".json")).exists() and not log.exists(), "Usa un directorio nuevo")
    monitor=Monitor()
    data=dict(group=group,policy=policy,profile=PROFILE,hardware=report["hardware"],
              runtime=report["runtime"],before=samples,rows=[],trace=trace is not None)
    print(time.strftime("%H:%M:%S"),tag,"cargando",flush=True)
    with serve(exe,path,PROFILES[PROFILE],log,monitor=monitor,startup_timeout=360,
               trace_file=trace) as (url, load):
        data["load_ms"]=load
        data["cache"]=observe(log)
        check_cache(PROFILE,data["cache"])
        data["ready"]=resources()
        require(safe(data["ready"]), "Recursos insuficientes al cargar")
        print(time.strftime("%H:%M:%S"),tag,f"listo {load/1000:.1f} s",flush=True)
        for i,(text,expected) in enumerate(CASES[group]):
            row,answer=monitor.measure(lambda:chat(url,text,reuse_prefix=policy=="reuse"))
            state=resources()
            row.update(index=i,question=digest(text),answer=digest(answer),
                       canonical=digest(normalize(answer)),state=state,
                       correct=normalize(answer)==normalize(expected))
            data["rows"].append(row)
            print(time.strftime("%H:%M:%S"),tag,i,"OK" if row["correct"] else "REVISAR",
                  f"{row['read_bytes']/1e9:.2f} GB · primer texto {row['first_visible_ms']/1000:.2f} s"
                  f" · total {row['wall_ms']/1000:.2f} s · tokens {row['prompt_tokens']}"
                  f" · reutilizados {row['cached_tokens']} · evaluados {row['evaluated_tokens']}"
                  f" · generados {row['generated']} · RAM {state['ram_free']/GIB:.1f} GiB", flush=True)
            require(safe(state) and not monitor.reason, "Fuera del margen de seguridad")
        if trace is not None:
            # The idle switch releases llama_context, which flushes MCT1.
            time.sleep(8)
    data["monitor"]=monitor.summary
    require(not monitor.reason, "Prueba interrumpida")
    if trace is not None:
        data["trace_bytes"]=trace.stat().st_size
        data["trace_sha256"]=sha256(trace.read_bytes()).hexdigest()
    write(out/(tag+".json"),data)
    print(tag,"fin",data.get("trace_bytes"),monitor.summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path,help="Carpeta de datos de E019")
    p.add_argument("out",type=Path)
    p.add_argument("group",choices=list(ORDER))
    p.add_argument("--wait",type=int,default=180)
    opts=p.parse_args()
    for policy in ORDER[opts.group]:
        trial(opts.root.resolve(),opts.out.resolve(),opts.group,policy,opts.wait)
        time.sleep(2)

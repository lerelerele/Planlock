"""Produce a Spanish CSV per request and a separate table of generation counters."""
import csv
from pathlib import Path
from run21 import read, RUN_ORDER, EXPERT, GIB, task, GROUPS, require
from timing21 import intervals
from audit21 import verify, verify_repeat, total, LIBRARY

NAMES={"cal":"Calibración","check":"Comprobación","repeat":"Repetición"}
POLICY={"base":"Control","plan":"Planlock 7"}


def es(x,n=3):
    return f"{x:.{n}f}".replace(".",",")


def export(ref,folder,to,library=LIBRARY):
    verify(ref,folder,library=library)
    verify_repeat(ref,folder,library=library)
    files=(to/"Planlock-E021.csv",to/"Planlock-E021-Pasos.csv")
    require(not any(p.exists() for p in files),"Ya existen las tablas")
    with files[0].open("x",encoding="utf-8-sig",newline="") as out, files[1].open(
            "x",encoding="utf-8-sig",newline="") as detail:
        summary=csv.writer(out,delimiter=";")
        steps=csv.writer(detail,delimiter=";")
        summary.writerow(["Grupo","Modo","Orden del modo","Consulta","Prueba","Referencia",
            "Salida correcta","Texto idéntico","Tokens de entrada","Entrada reutilizada",
            "Tokens generados incl. internos","Pasos de generación","Fallos GPU","Aciertos RAM",
            "Expertos leídos del modelo","Bytes de expertos en generación","Copias duplicadas (mediana)",
            "Pasos por segundo","Preparación de entrada (s)","Generación (s)","Primer texto (s)",
            "Respuesta completa (s)","Lecturas del proceso (bytes)","RAM libre al final (GiB)",
            "VRAM libre al final (GiB)","Temperatura final GPU (°C)"])
        steps.writerow(["Grupo","Modo","Consulta","Paso","Fallos GPU","Aciertos RAM",
                        "Expertos leídos del modelo","Bytes de expertos","Copias duplicadas",
                        "Intervalo desde el paso anterior (ms)"])
        count=0
        for g,order in RUN_ORDER.items():
            for n,p in enumerate(order,1):
                tag=g+"-"+p
                trial=read(folder/(tag+".json"))
                gaps=intervals(trial,read(folder/(tag+"-clock.json")))
                other=read(folder/(g+"-"+order[2-n]+".json"))["rows"]
                for i,(r,item) in enumerate(zip(trial["rows"],GROUPS[g],strict=True)):
                    m=total([r])
                    a,b=task(item)
                    if type(item)==int:
                        a=f"Lista de enteros desde {2300+item*11}"
                        b=", ".join(str(2310+item*11+k) for k in range(6))
                    state=r["state"]
                    summary.writerow([NAMES[g],POLICY[p],n,i+1,a,b,"Sí" if r["correct"] else "No",
                        "Sí" if r["answer"]==other[i]["answer"] else "No",r["prompt_tokens"],
                        r["cached_tokens"],r["generated"],m["steps"],m["gpu_misses"],m["ram_hits"],
                        m["disk_misses"],m["expert_bytes"],es(m["median_duplicates"],1),es(m["tps"]),
                        es(r["prompt_ms"]/1000),es(m["decode_ms"]/1000),es(r["first_visible_ms"]/1000),
                        es(r["wall_ms"]/1000),m["read_bytes"],es(state["ram_free"]/GIB),
                        es(state["vram_free"]/GIB),state["temp"]])
                    for j,(gpu,disk,dup) in enumerate(r["steps"]):
                        steps.writerow([NAMES[g],POLICY[p],i+1,j+1,gpu,gpu-disk,disk,disk*EXPERT,dup,
                                        es(gaps[i][j-1]/1000) if j else ""])
                        count+=1
    for path,rows,cols in zip(files,(28,count),(26,10)):
        with path.open(encoding="utf-8-sig",newline="") as stream:
            table=list(csv.reader(stream,delimiter=";"))
            require(len(table)==rows+1 and all(len(r)==cols for r in table),"CSV incompleto")
    return files


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("reference",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("to",type=Path)
    parser.add_argument("--library",default=LIBRARY,type=str.lower)
    a=parser.parse_args()
    for path in export(a.reference,a.folder,a.to,a.library):
        print(path.name)

"""Verify the comparison and export paired steps and per-request timings."""
from pathlib import Path
import csv
from audit22 import verify, read, require, SESSIONS, GIB, LIBRARY, reduction
from run21 import EXPERT

LABELS={"cross":("Lista inicial","Color","Traducción","Sucesor","Longitud en Python"),
        "fixed":("Suma en Python","Producto","Capital","Última letra")}


def es(x,n=3):
    return f"{x:.{n}f}".replace(".",",")


def export(data,folder,dest,library=LIBRARY):
    report=verify(data,folder,library=library)
    paths=[dest/f"Planlock-E022{s}.csv" for s in ("","-Pasos")]
    require(not any(p.exists() for p in paths),"Ya se han generado los CSV")
    nsteps=nrows=0
    with paths[0].open("x",encoding="utf-8-sig",newline="") as out, paths[1].open(
            "x",encoding="utf-8-sig",newline="") as detail:
        summary=csv.writer(out,delimiter=";")
        steps=csv.writer(detail,delimiter=";")
        summary.writerow(["Grupo","Sesión","Prueba","Salida correcta","Texto idéntico",
            "Tokens de entrada","Entrada reutilizada","Tokens generados incl. internos","Pasos de generación",
            "Pasos por segundo","Entrada (s)","Generación (s)","Primer texto (s)","Respuesta completa (s)",
            "Lecturas del proceso (bytes)","RAM libre al final (GiB)","VRAM libre al final (GiB)",
            "Temperatura final GPU (°C)"])
        steps.writerow(["Grupo","Prueba","Paso global desde 0","Sesión con control","Fallos GPU","Aciertos RAM",
            "Expertos leídos del modelo","Bytes de expertos","Duplicados","Bloques por método",
            "Bloques por vía nueva","Bloques reordenados","Lotes de RAM anticipados","Lotes con tareas pendientes",
            "Tiempo control (ms)","Tiempo variante (ms)","Reducción de tiempo (%)","Servicio control (ms)",
            "Servicio variante (ms)","Espera control (ms)","Espera variante (ms)"])
        for g,names in SESSIONS.items():
            runs=[read(folder/(name+".json"))["rows"] for name in names]
            for label,a,b in zip(LABELS[g],*runs,strict=True):
                for name,r in zip(names,(a,b)):
                    s=r["state"]
                    n=r["generated"]-1
                    summary.writerow(["Cruzado" if g=="cross" else "Fijo",name,label,
                        "Sí" if r["correct"] else "No","Sí" if a["answer"]==b["answer"] else "No",
                        r["prompt_tokens"],r["cached_tokens"],r["generated"],n,es(1000*n/r["decode_ms"]),
                        *(es(r[k]/1000) for k in ("prompt_ms","decode_ms","first_visible_ms","wall_ms")),
                        r["read_bytes"],es(s["ram_free"]/GIB),es(s["vram_free"]/GIB),s["temp"]])
                    nrows+=1
                if g=="fixed":
                    continue
                for l,r,(gpu,disk,dup) in zip(a["events"],b["events"],a["steps"],strict=True):
                    x,y=(r,l) if l["async"] else (l,r)
                    steps.writerow(["Inicial" if a["index"]==0 else "Chat",label,x["step"],
                        names[l["async"]],gpu,gpu-disk,disk,disk*EXPERT,dup,x["pieces"],y["fast"],
                        y["reorder"],y["hot"],y["mixed"],es(x["us"]/1000),es(y["us"]/1000),
                        es(reduction(x["us"],y["us"])),es(x["service"]/1000),es(y["service"]/1000),
                        es(x["wait"]/1000),es(y["wait"]/1000)])
                    nsteps+=1
    require(nrows==18 and nsteps==report["initial"]["steps"]+report["cross"]["steps"],"Tabla incompleta")
    return paths


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    for name in ("data","folder","dest"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--library",default=LIBRARY,type=str.lower)
    args=parser.parse_args()
    for p in export(args.data,args.folder,args.dest,args.library):
        print(p.name)

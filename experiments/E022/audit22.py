"""Replay the qualification from counters alone, without loading GPT-OSS."""
from pathlib import Path
from statistics import median
import math
from run22 import (SESSIONS, ITEMS, IO, PROFILE, LIBRARY, read, require, write, identity, safe,
                   digest, normalize, task, guard, budget, GIB)
from audit21 import validate as review21
from audit19 import stamp
from gpt120 import allowed


def check_run(data,name,old,ref,library=LIBRARY):
    group="cross" if name in SESSIONS["cross"] else "fixed"
    require((data["mode"],data["group"],data["profile"],data["library"])==
            (name,group,PROFILE,library),"Modo o compilación inesperados")
    require(data["cache"]==old["cache"] and data["runtime"]==old["runtime"] and
            data["hardware"]==old["hardware"],"Entorno distinto al de E0.21")
    rows=data["rows"]
    require(len(rows)==len(ITEMS[group]) and 0<data["load_ms"]<math.inf,"Sesión incompleta")
    require(allowed(PROFILE,budget(data["before"])),"Sin margen al inicio")
    states=data["before"]+[data["ready"]]+[r["state"] for r in rows]
    require(all(identity(s)==ref["hardware"] and safe(s) for s in states),"Recursos fuera de margen")
    m=data["monitor"]
    require(m["samples"]>0 and safe(dict(m,temp=m["max_temp"])),"Monitor fuera de margen")
    if group=="cross":
        review21(dict(data,group="check",policy="plan"),"check","plan",ref,library)
        pos=0
        for r,q in zip(rows,old["rows"],strict=True):
            require(all(r[k]==q[k] for k in ("question","answer","steps","generated","cached_tokens",
                    "prompt_tokens","evaluated_tokens","finish")),"No se reproduce la comparación de E0.21")
            ev=r["events"]
            require(len(ev)==len(r["steps"]),"Faltan tiempos de generación")
            for j,(step,e) in enumerate(zip(r["steps"],ev,strict=True),pos):
                guard(e,name,j)
                # Three arrays per expert. A 4,406,400-byte array needs three
                # 2 MiB pieces alone. Adjacent experts may be batched together.
                require(6*step[1]<=e["pieces"]<=9*step[1],"Número de bloques imposible")
            require(sum(e["us"] for e in ev)/1000 <= r["decode_ms"]+50,"Tiempo interno incoherente")
            pos+=len(ev)
        return rows
    for i,(r,item) in enumerate(zip(rows,ITEMS[group],strict=True)):
        query,target=task(item)
        require(r["question"]==digest(query) and r["index"]==i and r["kind"]=="chat" and
                r["correct"] and r["finish"]=="stop" and r["canonical"]==digest(normalize(target))
                and len(r["answer"])==64,"Respuesta de chat inválida")
        require(0<r["first_visible_ms"]<=r["wall_ms"]<math.inf and 0<r["decode_ms"]<=r["wall_ms"]
                and 0<r["prompt_ms"]<=r["wall_ms"] and r["read_bytes"]>0 and r["read_ops"]>0
                and 1<r["generated"]<=256 and 0<r["evaluated_tokens"]<=r["prompt_tokens"]<2048 and
                r["evaluated_tokens"]+r["cached_tokens"]==r["prompt_tokens"] and
                r["cached_tokens"]>=0 and (i>0 or not r["cached_tokens"])
                and "events" not in r and "steps" not in r,"Serie sin trazas incoherente")
    return rows


def reduction(a,b):
    return 100*(1-b/a) if a>0 else None


def paired(rows_a,rows_b):
    controls=[]
    streams=[]
    queries=[]
    for a,b in zip(rows_a,rows_b,strict=True):
        x,y=[],[]
        for left,right in zip(a["events"],b["events"],strict=True):
            require(left["step"]==right["step"] and left["async"]+right["async"]==1 and
                    left["pieces"]==right["pieces"],"Falta una de las modalidades o cambió el volumen")
            control,stream=(right,left) if left["async"] else (left,right)
            x.append(control)
            y.append(stream)
        controls.extend(x)
        streams.extend(y)
        queries.append(dict(steps=len(x),stock_us=sum(e["us"] for e in x),stream_us=sum(e["us"] for e in y)))
    def totals(events):
        return {field:sum(e[field] for e in events) for field in
                ("us","service","wait","pieces","fast","earlier","reorder","hot","mixed")}
    stock=totals(controls)
    stream=totals(streams)
    require(stock["us"]>0 and stock["pieces"]>0 and stream["fast"]>0,"Sin lecturas comparables")
    return dict(steps=len(controls),stock=stock,stream=stream,queries=queries,
                reduction_pct=reduction(stock["us"],stream["us"]),
                service_pct=reduction(stock["service"],stream["service"]),
                wait_pct=reduction(stock["wait"],stream["wait"]),
                wins=sum(r["stream_us"]<r["stock_us"] for r in queries),
                step_wins=sum(b["us"]<a["us"] for a,b in zip(controls,streams)),
                median_reduction_pct=median(reduction(a["us"],b["us"]) for a,b in zip(controls,streams)))


def fixed(rows_a,rows_b):
    matched=all(all(a[k]==b[k] for k in ("question","answer","generated","prompt_tokens","cached_tokens"))
                for a,b in zip(rows_a,rows_b,strict=True))
    def totals(rows):
        v={k:sum(r[k] for r in rows) for k in ("prompt_ms","decode_ms","wall_ms","read_bytes")}
        v["steps"]=sum(r["generated"]-1 for r in rows)
        v["tps"]=v["steps"]*1000/v["decode_ms"]
        return v
    x,y=totals(rows_a),totals(rows_b)
    return dict(matched=matched,stock=x,stream=y,speed_pct=100*(y["tps"]/x["tps"]-1),
                decode_pct=reduction(x["decode_ms"],y["decode_ms"]),
                wall_pct=reduction(x["wall_ms"],y["wall_ms"]),
                wins=sum(b["decode_ms"]<a["decode_ms"] for a,b in zip(rows_a,rows_b)))


def qualify(c,f):
    return bool(c["reduction_pct"]>=5 and c["wins"]>=3 and f["matched"] and
                f["decode_pct"]>=5 and f["wins"]>=3 and f["wall_pct"]>=-5)


def audit(data,folder,library=LIBRARY):
    ref=read(data/"E019"/"120b"/"selection.json")
    old=read(data/"E021"/"check-plan.json")
    review21(old,"check","plan",ref)
    runs={}
    sig={}
    for name in IO:
        trial=read(folder/(name+".json"))
        runs[name]=check_run(trial,name,old,ref,library)
        sig[name]=stamp(trial)
    cross=paired(runs["abba"][1:],runs["baab"][1:])
    check=fixed(runs["stock"],runs["stream"])
    return dict(schema=1,reference=stamp(old),engine=library,trials=sig,
                initial=paired(runs["abba"][:1],runs["baab"][:1]),cross=cross,
                fixed=check,qualified=qualify(cross,check))


def verify(data,folder,save=False,library=LIBRARY):
    report=audit(data,folder,library)
    path=folder/"decision.json"
    if save:
        write(path,report)
    require(read(path)==report,"La decisión no coincide con los resultados")
    return report


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--library",default=LIBRARY,type=str.lower)
    args=parser.parse_args()
    result=verify(args.data,args.folder,args.save,args.library)
    for group,key in (("cross","reduction_pct"),("fixed","decode_pct")):
        print(group, "reducción de tiempo",round(result[group][key],2),"% · victorias",result[group]["wins"])
    print("Cumple los dos criterios de velocidad y equivalencia",result["qualified"])

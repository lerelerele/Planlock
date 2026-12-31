"""Validate independent user turns before enabling volatile prefix reuse."""
import math
import re
from statistics import median
from run20 import CASES, ORDER, PROFILE, check_cache, digest, identity, normalize, read, require, safe
from audit19 import stamp
from gpt120 import BINARY, SHA, REVISION, allowed
from placement import budget


def check_trial(data,group,policy):
    require((data["group"],data["policy"],data["profile"],data["trace"])==
            (group,policy,PROFILE,group=="cal"),"Grupo, modo o perfil no coinciden")
    runtime=data["runtime"]
    require(runtime["binary"]==BINARY and runtime["manifest"]==REVISION and runtime["blob"]=="sha256:"+SHA
            and runtime["context"]==2048 and runtime["batch"]==128 and runtime["threads"]==8
            and runtime["backend"]=="Vulkan","Entorno inesperado")
    check_cache(PROFILE,data["cache"])
    m=data["monitor"]
    require(m["samples"]>0 and safe(dict(m,temp=m["max_temp"])) and 0<data["load_ms"]<math.inf,
            "Fuera del margen de seguridad")
    require(len(data["rows"])==len(CASES[group]) and safe(data["ready"]), "Faltan consultas")
    require(all(identity(s)==data["hardware"] for s in data["before"]+[data["ready"]]),
            "Equipo distinto")
    for i,((question,expected),row) in enumerate(zip(CASES[group],data["rows"],strict=True)):
        require(i==row["index"] and row["question"]==digest(question),"Cambió la consulta")
        require(row["correct"] and row["canonical"]==digest(normalize(expected))
                and re.fullmatch(r"[a-f0-9]{64}",row["answer"]) and row["finish"]=="stop",
                "Respuesta inesperada o incompleta")
        require(0<row["first_visible_ms"]<=row["wall_ms"]<math.inf and 0<row["generated"]<=256
                and row["read_bytes"]>0 and row["read_ops"]>0,"Medición incompleta")
        require(0<row["evaluated_tokens"]<=row["prompt_tokens"]<2048 and
                row["evaluated_tokens"]+row["cached_tokens"]==row["prompt_tokens"],
                "No cuadran los tokens")
        if i==0 or policy=="base":
            require(row["cached_tokens"]==0,"Reutilización en el control o en frío")
        require(identity(row["state"])==data["hardware"] and safe(row["state"]),"Recursos fuera de margen")


def paired(base,reuse):
    a,b=base["rows"],reuse["rows"]
    require(len(a)==len(b)==4 and all(x["question"]==y["question"] and
            x["prompt_tokens"]==y["prompt_tokens"] for x,y in zip(a,b)), "Pares no comparables")
    equal=all(x["answer"]==y["answer"] for x,y in zip(a,b))
    result=dict(exact=equal,cached=[r["cached_tokens"] for r in b],
                generated_match=all(x["generated"]==y["generated"] for x,y in zip(a,b)))
    for field in ("read_bytes","first_visible_ms","wall_ms","evaluated_tokens"):
        xs=[r[field] for r in a[1:]]
        ys=[r[field] for r in b[1:]]
        pct=[100*(1-y/x) for x,y in zip(xs,ys)]
        result[field]=dict(base=median(xs),reuse=median(ys),paired_pct=median(pct),
                           wins=sum(y<x for x,y in zip(xs,ys)),sum_base=sum(xs),sum_reuse=sum(ys))
    result["pass"]=(equal and min(result["cached"][1:])>0 and
                    all(result[f]["paired_pct"]>=5 and result[f]["wins"]>=2
                        for f in ("read_bytes","first_visible_ms")) and result["wall_ms"]["paired_pct"]>=-5)
    return result


def audit(folder,ref):
    require(PROFILE in ref["results"] and ref["results"][PROFILE]["valid"], "Perfil sin medir")
    reports={}
    signatures={}
    for group in ORDER:
        data={}
        for policy in ORDER[group]:
            tag=group+"-"+policy
            d=read(folder/(tag+".json"))
            check_trial(d,group,policy)
            require(d["cache"]==ref["results"][PROFILE]["cache"] and d["runtime"]==ref["runtime"]
                    and d["hardware"]==ref["hardware"],"Entorno distinto de E0.19")
            require(allowed(PROFILE,budget(d["before"])),"Sin margen al inicio para el perfil medido")
            data[policy]=d
            signatures[tag]=stamp(d)
        reports[group]=paired(data["base"],data["reuse"])
    enabled=all(item["pass"] for item in reports.values())
    return dict(schema=1,profile=PROFILE,reference=stamp(ref),trials=signatures,
                groups=reports,enable_reuse=enabled)

"""Independent, offline review of matched generation trials. Does not launch a server."""
from pathlib import Path
import math
from statistics import median
from run21 import (PROFILE, GROUPS, ORDER, LIBRARY, EXPERT, task, normalize, identity, digest,
                   check_cache, allowed, budget, safe, read, require, write)
from audit19 import stamp
from gpt120 import BINARY, SHA, REVISION


def validate(trial,group,policy,ref,library=LIBRARY):
    require((trial["group"],trial["policy"],trial["profile"],trial["library"])==
            (group,policy,PROFILE,library),"Grupo, política o biblioteca incorrectos")
    env=trial["runtime"]
    require(env==ref["runtime"] and env["binary"]==BINARY and env["blob"]=="sha256:"+SHA
            and env["manifest"]==REVISION and env["context"]==2048 and env["backend"]=="Vulkan"
            and env["batch"]==128 and env["threads"]==8,"Entorno incompatible")
    require(ref["results"][PROFILE]["valid"] and trial["cache"]==ref["results"][PROFILE]["cache"],
            "Cambió la caché")
    cache=trial["cache"]
    check_cache(PROFILE,cache)
    require((cache["gpu_slots"],cache["host_slots"])==(811,974),"Perfil sin verificar")
    require(allowed(PROFILE,budget(trial["before"])) and 0<trial["load_ms"]<math.inf,"Inicio inválido")
    require(len(trial["rows"])==len(GROUPS[group]),"Consultas incompletas")
    states=trial["before"]+[trial["ready"]]+[r["state"] for r in trial["rows"]]
    require(trial["hardware"]==ref["hardware"] and all(identity(s)==trial["hardware"] and safe(s)
            for s in states),"Estado del equipo inválido")
    m=trial["monitor"]
    require(m["samples"]>0 and safe(dict(m,temp=m["max_temp"])),"Margen de memoria o térmico insuficiente")
    for i,(r,item) in enumerate(zip(trial["rows"],GROUPS[group],strict=True)):
        q,target=task(item)
        require(r["index"]==i and r["question"]==digest(q) and r["correct"],"Pregunta o respuesta inesperada")
        if type(item)==int:
            require(r["answer"]==target and r["kind"]=="completion" and r["finish"]=="limit"
                    and r["generated"]==24 and not r["cached_tokens"],"Continuación incorrecta")
        else:
            require(r["kind"]=="chat" and r["finish"]=="stop" and r["canonical"]==digest(normalize(target))
                    and len(r["answer"])==64 and 0<=r["cached_tokens"]<r["prompt_tokens"]
                    and r["evaluated_tokens"]+r["cached_tokens"]==r["prompt_tokens"],"Respuesta incorrecta")
        require(r["read_bytes"]>0 and r["read_ops"]>0 and
                0<r["first_visible_ms"]<=r["wall_ms"]<math.inf and 0<r["decode_ms"]<=r["wall_ms"]
                and 0<r["prompt_ms"]<=r["wall_ms"] and 0<r["prompt_tokens"]<2048 and
                1<len(r["steps"])==r["generated"]-1<256, "Mediciones incompletas")
        for step in r["steps"]:
            require(len(step)==3 and all(type(v)==int for v in step)
                    and 0<=step[1]<=step[0]<=144 and 0<=step[2]<=811,"Contadores imposibles")
        require(sum(t[1] for t in r["steps"])*EXPERT<=r["read_bytes"],"Faltan bytes leídos")
    return trial["rows"]


def total(rows):
    steps=[s for r in rows for s in r["steps"]]
    gpu,disk,dup=zip(*steps)
    ms=sum(r["decode_ms"] for r in rows)
    return dict(steps=len(steps),gpu_misses=sum(gpu),ram_hits=sum(gpu)-sum(disk),
                disk_misses=sum(disk),expert_bytes=sum(disk)*EXPERT,
                median_duplicates=median(dup),decode_ms=ms,tps=1000*len(steps)/ms,
                wall_ms=sum(r["wall_ms"] for r in rows),read_bytes=sum(r["read_bytes"] for r in rows))


def compare(a,b):
    require(len(a)==len(b)>0,"Serie incompleta")
    eq=all(x["answer"]==y["answer"] and x["prompt_tokens"]==y["prompt_tokens"]
           and x["cached_tokens"]==y["cached_tokens"] and x["generated"]==y["generated"]
           and [s[0] for s in x["steps"]]==[s[0] for s in y["steps"]] for x,y in zip(a,b))
    A,B=total(a),total(b)
    def pct(k):
        return 100*(1-B[k]/A[k]) if A[k] else 0
    return dict(base=A,plan=B,matched=eq,disk_pct=pct("disk_misses"),decode_pct=pct("decode_ms"),
                wall_pct=pct("wall_ms"),reads_pct=pct("read_bytes"),speed_pct=100*(B["tps"]/A["tps"]-1),
                disk_wins=sum(total([x])["disk_misses"]>total([y])["disk_misses"] for x,y in zip(a,b)),
                time_wins=sum(x["decode_ms"]>y["decode_ms"] for x,y in zip(a,b)))


def audit(folder,ref,library=LIBRARY):
    signatures={}
    groups={}
    for group in ORDER:
        rows={}
        for policy in ORDER[group]:
            tag=group+"-"+policy
            d=read(folder/(tag+".json"))
            rows[policy]=validate(d,group,policy,ref,library)
            signatures[tag]=stamp(d)
        # Compare list generation and chat separately. Entry 0 is also reported as a cold start.
        a,b=rows["base"],rows["plan"]
        primary=compare(a[:4],b[:4]) if group=="cal" else compare(a[1:],b[1:])
        valid=(compare(a,b)["matched"] and primary["disk_pct"]>=5 and primary["disk_wins"]>=3
               and primary["decode_pct"]>=5 and primary["time_wins"]>=3 and primary["wall_pct"]>=-5)
        groups[group]=dict(primary=primary,whole=compare(a,b),cold=compare(a[:1],b[:1]),passed=valid)
    return dict(schema=1,reference=stamp(ref),library=library,profile=PROFILE,trials=signatures,
                groups=groups,qualified=all(g["passed"] for g in groups.values()))


def repeat(folder,ref,library=LIBRARY):
    rows={}
    deterministic=True
    pairs={}
    signatures={}
    for policy in ("base","plan"):
        first=read(folder/f"cal-{policy}.json")
        old=validate(first,"cal",policy,ref,library)[:4]
        trial=read(folder/f"repeat-{policy}.json")
        new=validate(trial,"repeat",policy,ref,library)
        signatures[policy]=stamp(trial)
        deterministic=deterministic and all(
            x["answer"]==y["answer"] and x["steps"]==y["steps"] for x,y in zip(old,new,strict=True))
        rows[policy]=new
        pairs[policy]=old+new
    return dict(trials=signatures,repeat=compare(rows["base"],rows["plan"]),
                pooled=compare(pairs["base"],pairs["plan"]),identical_steps=deterministic)

def verify(ref,folder,save=False,library=LIBRARY):
    decision=audit(folder,read(ref),library)
    path=folder/"decision.json"
    if save:
        write(path,decision)
    require(read(path)==decision,"La decisión no coincide con los datos")
    return decision


def verify_repeat(ref,folder,save=False,library=LIBRARY):
    data=repeat(folder,read(ref),library)
    path=folder/"repeat.json"
    if save:
        write(path,data)
    require(read(path)==data,"La repetición no coincide con los datos")
    return data


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--save",action="store_true")
    p.add_argument("--repeat",action="store_true")
    p.add_argument("--library",default=LIBRARY,type=str.lower,help="SHA-256 explícito de una nueva compilación")
    args=p.parse_args()
    result=verify(args.reference,args.folder,args.save,args.library)
    for name,item in result["groups"].items():
        s=item["primary"]
        print(name,"pares correctos",s["matched"],"ahorro de expertos leídos",round(s["disk_pct"],2),
              "% · cambio en pasos/s",round(s["speed_pct"],2),"% · supera el criterio",item["passed"])
    print("Cumple los criterios para ambas tareas",result["qualified"])
    print("Cumple el criterio de chat por separado",result["groups"]["check"]["passed"])
    if args.repeat:
        retest=verify_repeat(args.reference,args.folder,args.save,args.library)
        print("Repetición exacta de contadores",retest["identical_steps"],
              "cambio en pasos/s de ambas series de listas",round(retest["pooled"]["speed_pct"],2),"%")

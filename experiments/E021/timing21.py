"""Time gaps between completed layer-35 transfers. Omit the first step of each request."""
import re
from statistics import median
from pathlib import Path
from run21 import LINE, RUN_ORDER, EXPERT, read, require, write


def capture(log,trial):
    parsed=[]
    for line in log.read_text(encoding="utf-8-sig",errors="replace").splitlines():
        match=LINE.search(line)
        if not match:
            continue
        clock=re.match(r"^(\d+)\.(\d\d)\.(\d{3})\.(\d{3}) I ",line)
        require(clock is not None, "Marca de tiempo desconocida")
        m,s,ms,us=map(int,clock.groups())
        now=((60*m+s)*1000+ms)*1000+us
        mode,g,d,n,dup,fail=map(int,match.groups())
        require(not fail and n==d*EXPERT and mode==(7 if trial["policy"]=="plan" else 0),
                "Contadores de lectura alterados")
        parsed.append((now,[g,d,dup]))
    steps=[step for r in trial["rows"] for step in r["steps"]]
    require([x[1] for x in parsed]==steps,"No coincide la lista de pasos")
    return [x[0] for x in parsed]


def intervals(trial,clock):
    require(len(clock)==sum(len(r["steps"]) for r in trial["rows"]) and
            all(type(t)==int and t>0 for t in clock) and all(a<b for a,b in zip(clock,clock[1:])),
            "Faltan tiempos del motor")
    result=[]
    cursor=0
    for row in trial["rows"]:
        steps=row["steps"]
        times=clock[cursor:cursor+len(steps)]
        gaps=[t-s for s,t in zip(times,times[1:])]
        require(sum(gaps)<=row["decode_ms"]*1000+50000,"Duración de pasos incoherente")
        result.append(gaps)
        cursor+=len(steps)
    return result


def compare_gaps(base,plan,base_times,plan_times,indices):
    a=intervals(base,base_times)
    b=intervals(plan,plan_times)
    same=[]
    for i in indices:
        xs=base["rows"][i]
        ys=plan["rows"][i]
        if xs["answer"]!=ys["answer"] or len(a[i])!=len(b[i]):
            continue
        for j,(ta,tb) in enumerate(zip(a[i],b[i]),1):
            # Two consecutive equal counts help control for queued work.
            if all(xs["steps"][h][:2]==ys["steps"][h][:2] for h in (j-1,j)):
                same.append((ta,tb))
    return dict(pairs=len(same),
                median_ms_base=median(p[0] for p in same)/1000 if same else None,
                median_ms_plan=median(p[1] for p in same)/1000 if same else None,
                median_difference_ms=median(y-x for x,y in same)/1000 if same else None)


def inspect(folder,source=None):
    clocks={}
    report={}
    for group in RUN_ORDER:
        trials={}
        for policy in RUN_ORDER[group]:
            name=group+"-"+policy
            trial=read(folder/(name+".json"))
            trials[policy]=trial
            file=folder/(name+"-clock.json")
            if source is not None:
                write(file,capture(source/(name+".log"),trial))
            clocks[policy]=read(file)
        report[group]=compare_gaps(trials["base"],trials["plan"],clocks["base"],clocks["plan"],
                                   range(1,5) if group=="check" else range(4))
    return report


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--logs",type=Path)
    args=parser.parse_args()
    print(inspect(args.folder,args.logs))

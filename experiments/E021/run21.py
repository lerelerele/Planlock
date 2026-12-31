from pathlib import Path
import sys,os,hashlib,time,re,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"E020"))
from run20 import reference, identity, digest, normalize, PROFILE, CASES
from gpt120 import fits_again, allowed, check_cache, observe, expected, PROFILES, runtime
from inventory19 import GIB, MIB, read, require, resources, write
from placement import probe, budget
from bench19 import safe, prompt
from native19 import serve, chat, generate
from monitor19 import Monitor
from gpt120 import wait_ready,identify
from contextlib import contextmanager

# All control and candidate trials use the same local build except 'stock'.
LIBRARY = "ef69b885cdbdd9197da1c95deb3aaa58e4ddc12da1782ebb33fb81aa4f0b000b"
STOCK = "794f530979868ea823133b69b494c323308d3cbbfbac91a03b16cfcc4529a52f"
GROUPS={
    "repeat": (0,1,2,3),
    "cal": (0,1,2,3,("cal",0)),
    "check": (6,("check",0),("check",1),("check",2),("check",3)),
}
ORDER={"cal":("base","plan"),"check":("plan","base")}
RUN_ORDER={**ORDER,"repeat":("plan","base")}
LINE=re.compile(r"Planlock21 step mode=(\d+) gpu=(\d+) disk=(\d+) bytes=(\d+) duplicate=(\d+) fallback=(\d+)")
EXPERT=13219200

def library_id(engine):
    return hashlib.sha256((engine/"llama.dll").read_bytes()).hexdigest()

def validate_engine(original,engine,policy,library=LIBRARY):
    require(re.fullmatch(r"[a-f0-9]{64}",library) and library!=STOCK,"Huella de compilación incorrecta")
    require(policy in ("stock","base","plan"),"Política inválida")
    for folder,sig in ((original,STOCK),(engine,STOCK if policy=="stock" else library)):
        require(library_id(folder)==sig, "Cambió la biblioteca del motor")
    def files(folder):
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in folder.iterdir() if p.suffix.lower() in (".exe",".dll") and p.name!="llama.dll"}
    require(files(engine)==files(original),"Diferencia en los componentes auxiliares del motor")


@contextmanager
def options(policy,counters):
    saved=dict(os.environ)
    try:
        os.environ["PLANLOCK_RESIDENT"]="7" if policy=="plan" else "0"
        os.environ["PLANLOCK_COUNTERS"]="1" if counters else "0"
        yield
    finally:
        for name in ("PLANLOCK_RESIDENT","PLANLOCK_COUNTERS"):
            if name in saved:
                os.environ[name]=saved[name]
            else:
                os.environ.pop(name,None)


def check_flags(log,policy,counters):
    text=log.read_text(encoding="utf-8",errors="replace")
    matches=re.findall(r"Planlock21 mode=(\d+) counters=(\d+)",text)
    expected=("7" if policy=="plan" else "0",str(int(counters)))
    require((policy=="stock" and not matches) or
            (policy!="stock" and matches and all(pair==expected for pair in matches)),
            "No se confirmó la política de memoria solicitada")


def steps(log,start,count,policy):
    with log.open("rb") as f:
        f.seek(start)
        found=LINE.findall(f.read().decode("utf-8",errors="replace"))
    require(len(found)==count, f"El motor entregó {len(found)} muestras. Se esperaban {count}.")
    rows=[]
    for raw in found:
        mode,gpu,disk,n,dup,fail=map(int,raw)
        require(mode==(7 if policy=="plan" else 0) and not fail
                and 0<=disk<=gpu<=144 and 0<=dup<=811 and n==EXPERT*disk,"Contador inválido")
        rows.append([gpu,disk,dup])
    return rows


def task(item):
    if type(item)==int:
        return prompt(item),expected(item)
    return CASES[item[0]][item[1]]


def run_trial(root,out,engine,group,policy,wait=90,library=LIBRARY):
    original,path,ref,b,m=reference(root)
    validate_engine(original.parent,engine,policy,library)
    exe=engine/"llama-server.exe"
    require(runtime(exe,identify(root/"120b")[1])==ref["runtime"],"Cambió el entorno")
    before=wait_ready(PROFILE,wait)
    require(fits_again(PROFILE,budget(before),b,m) and identity(before[0])==ref["hardware"],
            "Sin margen para la prueba")
    tag=group+"-"+policy
    out.mkdir(exist_ok=True,parents=True)
    log=out/(tag+".log")
    dest=out/(tag+".json")
    require(not log.exists() and not dest.exists(),"Usa otra carpeta para repetir")
    monitor=Monitor()
    counters=policy!="stock"
    data=dict(group=group,policy=policy,profile=PROFILE,runtime=ref["runtime"],hardware=ref["hardware"],
              library=library_id(engine),before=before,rows=[])
    print(time.strftime("%H:%M:%S"),tag,"cargando",flush=True)
    with options(policy,counters),serve(exe,path,PROFILES[PROFILE],log,monitor=monitor,startup_timeout=360) as (url,load):
        data.update(load_ms=load,cache=observe(log),ready=resources())
        check_flags(log,policy,counters)
        check_cache(PROFILE,data["cache"])
        require(safe(data["ready"]), "Recursos insuficientes")
        print(time.strftime("%H:%M:%S"),tag,f"listo {load/1000:.2f} s",flush=True)
        for i,item in enumerate(GROUPS[group]):
            question,exp=task(item)
            start=log.stat().st_size
            if type(item)==int:
                r,answer=monitor.measure(generate,url,item)
                row=dict(generated=r["tokens"],decode_ms=r["eval_ms"],prompt_tokens=r["prompt_tokens"],
                         cached_tokens=r["cached"],evaluated_tokens=r["prompt_tokens"],finish="limit",
                         first_visible_ms=r["ttft_ms"],kind="completion",correct=digest(answer)==exp)
            else:
                r,answer=monitor.measure(lambda:chat(url,question,reuse_prefix=True))
                row=dict(r,kind="chat",correct=normalize(answer)==normalize(exp))
            row.update(index=i,question=digest(question),answer=digest(answer),canonical=digest(normalize(answer)),
                       state=resources(),**{k:r[k] for k in ("wall_ms","read_bytes","read_ops","prompt_ms")})
            n=row["generated"]-1
            require(n>0 and row["decode_ms"]>0,"Sin generación medible")
            if counters:
                row["steps"]=steps(log,start,n,policy)
            data["rows"].append(row)
            misses=sum(q[1] for q in row.get("steps",[]))
            print(time.strftime("%H:%M:%S"),tag,i,"OK" if row["correct"] else "REVISAR",
                  f"{n} pasos · {1000*n/row['decode_ms']:.3f} t/s · {misses} fallos en RAM"
                  f" · lecturas {row['read_bytes']/1e9:.2f} GB · total {row['wall_ms']/1000:.2f} s"
                  f" · RAM libre {row['state']['ram_free']/GIB:.2f} GiB",flush=True)
            require(safe(row["state"]) and not monitor.reason,"Prueba fuera de margen")
        require("disabled after a failed read" not in log.read_text(encoding="utf-8",errors="replace"),
                "Error de lectura directa")
    data["monitor"]=monitor.summary
    require(not monitor.reason,"Prueba interrumpida")
    write(dest,data)
    print(tag,"fin",monitor.summary,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("engine",type=Path)
    parser.add_argument("group",choices=list(RUN_ORDER))
    parser.add_argument("--policy",choices=["stock","base","plan"])
    parser.add_argument("--wait",type=int,default=120)
    parser.add_argument("--library",default=LIBRARY,type=str.lower,help="SHA-256 de una compilación nueva para el ensayo")
    a=parser.parse_args()
    for policy in ((a.policy,) if a.policy else RUN_ORDER[a.group]):
        engine=a.root/"engine" if policy=="stock" else a.engine
        run_trial(a.root.resolve(),a.out.resolve(),engine.resolve(),a.group,policy,a.wait,a.library)
        time.sleep(3)

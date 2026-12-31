"""Local-only single-device reference. Use an installed model and an idle Ollama instance."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request

URL = "http://127.0.0.1:11434/api/"
MODEL = "qwen3.5:4b"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def api(path, body=None):
    data=None if body is None else json.dumps(body).encode()
    return OPENER.open(urllib.request.Request(URL+path,data=data,headers={"Content-Type":"application/json"}),timeout=100)


def get(path,body=None):
    with api(path,body) as f:
        return json.load(f)


def device():
    raw=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free,utilization.gpu,driver_version",
                                 "--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(raw)!=1:
        raise RuntimeError("Esta referencia requiere una sola GPU visible")
    name,total,free,util,driver=[x.strip() for x in raw[0].split(",")]
    return dict(name=name,total_mib=int(total),free_mib=int(free),util_pct=int(util),driver=driver)


def check_idle(samples):
    if any(s["free_mib"]<8000 or s["util_pct"]>15 for s in samples):
        raise RuntimeError("GPU ocupada. Se aplaza la prueba.")


def percentile(values,fraction):
    return sorted(values)[math.ceil(len(values)*fraction)-1]


def request(model,context,target,idx):
    # A distinct prefix per query limits cross-request reuse of the prompt cache.
    prompt=f"Serie {idx:04d}. Enumera de forma consecutiva cien números enteros desde {2000+idx}. Escribe solo los números separados por comas."
    body=dict(model=model,prompt=prompt,think=False,stream=True,keep_alive="60s",
              options=dict(temperature=0,seed=1337,num_ctx=context,num_predict=target))
    result=hashlib.sha256()
    t=time.perf_counter()
    first=last=None
    with api("generate",body) as stream:
        for line in stream:
            chunk=json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])
            if chunk.get("response"):
                if first is None:
                    first=time.perf_counter()
                result.update(chunk["response"].encode())
            if chunk.get("done"):
                last=chunk
                break
    elapsed=time.perf_counter()-t
    if first is None or not last or last.get("eval_count",0)<=0 or last.get("eval_duration",0)<=0:
        raise RuntimeError("Respuesta sin medición completa")
    return dict(index=idx,ttft_ms=1000*(first-t),wall_ms=1000*elapsed,
                prompt_tokens=last.get("prompt_eval_count"),tokens=last["eval_count"],
                load_ms=last.get("load_duration",0)/1e6,
                decode_tps=last["eval_count"]*1e9/last["eval_duration"],
                finish=last.get("done_reason"),digest=result.hexdigest())


def bench(out,repetitions):
    model=next((x for x in get("tags")["models"] if x["name"]==MODEL),None)
    if not model or model["details"].get("quantization_level")!="Q4_K_M":
        raise RuntimeError("El modelo Q4_K_M debe estar disponible en local")
    version=get("version")["version"]
    samples=[]
    for i in range(4):
        if i:time.sleep(1)
        samples.append(device())
    check_idle(samples)
    if get("ps")["models"]:
        raise RuntimeError("Hay modelos en uso. No se modificarán.")
    rows=[]
    report=dict(model=MODEL,digest=model["digest"],quant="Q4_K_M",version=version,
                preflight=samples,ctx=4096,token_limit=64,measurements=rows)
    loaded=False
    try:
        # Only the model requested by this experiment will be released.
        cold=request(MODEL,4096,64,0)
        loaded=True
        report["cold"]=cold
        active=get("ps")["models"]
        if len(active)!=1 or active[0]["digest"]!=model["digest"]:
            raise RuntimeError("Cambió la instancia de Ollama")
        info=active[0]
        report["resident"]={k:info.get(k) for k in ("size","size_vram","context_length")}
        if info.get("size_vram",0)<=0 or info.get("size_vram")!=info.get("size"):
            raise RuntimeError("El modelo no está totalmente en la GPU")
        if info.get("context_length",4096)!=4096:
            raise RuntimeError("Contexto distinto")
        report["loaded_gpu"]=device()
        report["warmup"]=request(MODEL,4096,64,1)
        for i in range(repetitions):
            rows.append(request(MODEL,4096,64,i+2))
            if (i+1)%5==0:
                if device()["free_mib"]<1800:
                    raise RuntimeError("Memoria insuficiente para mantener la prueba aislada")
        report["last_gpu"]=device()
        final=get("ps")["models"]
        if len(final)!=1 or final[0].get("digest")!=model["digest"] or final[0]["size_vram"]!=info["size_vram"]:
            raise RuntimeError("Cambió la residencia del modelo")
    finally:
        if loaded:
            current=get("ps")["models"]
            if len(current)==1 and current[0]["digest"]==model["digest"]:
                get("generate",dict(model=MODEL,keep_alive=0,stream=False))
    report["summary"]=dict(requests=len(rows),median_decode_tps=statistics.median(r["decode_tps"] for r in rows),
                           median_ttft_ms=statistics.median(r["ttft_ms"] for r in rows),
                           p95_ttft_ms=percentile([r["ttft_ms"] for r in rows],.95),
                           p95_wall_ms=percentile([r["wall_ms"] for r in rows],.95))
    out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report["resident"],report["summary"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--requests",type=int,default=20,choices=(2,20,50))
    a=p.parse_args()
    if a.out.exists():p.error("Use a new output file")
    bench(a.out,a.requests)

"""Temporary offline llama.cpp server. Bind to loopback only, use the installed GGUF files."""
import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import secrets
import subprocess
import time
import urllib.request

from bench19 import TOKENS, prompt, safe
from inventory19 import GIB, MIB, MODEL, MOE, local_gguf, read, require, resources, write, HTTP
from placement import BATCH, CTX, budget, probe
from mapping19 import native_plan, options


def local_info(inventory, model):
    info = read(inventory)["dense" if model==MODEL else "sparse"]
    path, manifest, blob = local_gguf(model)
    require((info["manifest"],info["blob"],info["bytes"]) == (manifest,blob,path.stat().st_size), "Cambió el modelo")
    return info,path


_LOCAL_TOKEN = secrets.token_urlsafe(32)


def query(url, path, body=None):
    raw = None if body is None else json.dumps(body).encode()
    return HTTP.open(urllib.request.Request(url+"/"+path,data=raw,headers={"Content-Type":"application/json","Authorization":"Bearer "+_LOCAL_TOKEN}),
                     timeout=140 if body is not None else 2)


def chat(url, question, *, emit=False, reuse_prefix=False):
    """Time only the public answer. Discard reasoning fields and never log prompts."""
    payload = dict(messages=[dict(role="user",content=question)], stream=True, max_tokens=256,
                   temperature=0, seed=19019, cache_prompt=reuse_prefix, reasoning_effort="low",
                   stream_options={"include_usage": True})
    first = finish = None
    finished = False
    parts = []
    usage = {}
    timings = {}
    start = time.perf_counter()
    with query(url, "v1/chat/completions", payload) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                finished = True
                break
            event = json.loads(line[6:])
            require("error" not in event, "Error en la generación")
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for item in event["choices"]:
                finish = item.get("finish_reason") or finish
                token = item.get("delta", {}).get("content")
                if token:
                    if first is None:
                        first = time.perf_counter()
                    parts.append(token)
                    if emit:
                        print(token, end="", flush=True)
    wall_ms = 1000*(time.perf_counter()-start)
    if emit:
        print()
        if finish == "length":
            print("Se alcanzó el límite de 256 tokens de salida.")
    require(first and finished, "El motor no terminó una respuesta visible")
    return dict(first_visible_ms=1000*(first-start), wall_ms=wall_ms, finish=finish,
                generated=usage.get("completion_tokens"), prompt_tokens=usage.get("prompt_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", timings.get("cache_n")),
                evaluated_tokens=timings.get("prompt_n"), prompt_ms=timings.get("prompt_ms"),
                decode_ms=timings.get("predicted_ms")), "".join(parts)


def generate(url, index, custom=None):
    text = prompt(index) if custom is None else custom
    config = dict(prompt=text,n_predict=TOKENS if custom is None else 160,temperature=0,seed=19019,
                  stream=True,cache_prompt=False,ignore_eos=custom is None)
    tic = time.perf_counter()
    first = None
    final = None
    pieces = []
    with query(url, "completion", config) as stream:
        for line in stream:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            require("error" not in event, "El motor devolvió un error")
            if event.get("content"):
                if first is None:
                    first = time.perf_counter()
                pieces.append(event["content"])
            if event.get("stop"):
                final = event
                break
    wall = (time.perf_counter()-tic)*1000
    require(first and final and final.get("timings"),"Respuesta incompleta")
    t = final["timings"]
    answer = "".join(pieces)
    return dict(index=index, input_sha256=hashlib.sha256(text.encode()).hexdigest(),
                output_sha256=hashlib.sha256(answer.encode()).hexdigest(), tokens=t["predicted_n"],
                prompt_tokens=t["prompt_n"], cached=t.get("cache_n"), prompt_ms=t["prompt_ms"],
                eval_ms=t["predicted_ms"], server_tps=t["predicted_per_second"],
                tps=1000*t["predicted_n"]/t["predicted_ms"],
                ttft_ms=1000*(first-tic), wall_ms=wall), answer


@dataclass(frozen=True)
class ExpertCache:
    gpu_mib: int
    host_mib: int

    def __post_init__(self):
        require(all(type(n) is int and n > 0 for n in (self.gpu_mib, self.host_mib)),
                "Tamaño de caché inválido")


def args_for(key):
    if key=="auto":
        return ["--fit","on"]
    if isinstance(key, int):
        return ["--fit","off","-ngl",str(key)]
    if key=="moe_fit_8g":
        return ["--moe-cache-fit","--fit-target","1536","--moe-cache-host-mib","8192"]
    if key=="moe_auto":
        return ["--moe-cache-fit"]
    if key=="moe_tiers":
        key = ExpertCache(6144, 2048)
    if isinstance(key, ExpertCache):
        return ["-ngl","all","-cmoe","--moe-cache-mib",str(key.gpu_mib),
                "--moe-cache-host-mib",str(key.host_mib),"--fit","off"]
    raise ValueError("Configuración desconocida")


@contextlib.contextmanager
def serve(exe, path, key, log, mode='mmap', *, monitor=None, startup_timeout=160, trace_file=None):
    require(mode in ('mmap','none'), 'Modo de carga no permitido')
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    url=f"http://127.0.0.1:{port}"
    args = [str(exe), "--offline", "--host", "127.0.0.1","--port",str(port),"--no-webui",
            "-m",str(path),"--alias","planlock-local", "-c",str(CTX), "-b",str(BATCH),"-ub",str(BATCH),
            "-np","1","-lv","4","--cache-ram","0","-lm",mode,"-t","8","-tb","8", *args_for(key)]
    start=time.perf_counter()
    env=dict(os.environ, LLAMA_API_KEY=_LOCAL_TOKEN)
    env.pop("LLAMA_MOE_CACHE_DIRECT_IO",None)
    env.pop("LLAMA_MOE_CACHE_TRACE",None)
    if trace_file is not None:
        require(not trace_file.exists(), "La traza ya existe")
        env["LLAMA_MOE_CACHE_TRACE"]=str(trace_file.resolve())
        # Unloading after an idle period closes the buffered trace on Windows.
        args.extend(["--sleep-idle-seconds","5"])
    if key in ("moe_tiers","moe_fit_8g") or isinstance(key, ExpertCache):
        env["LLAMA_MOE_CACHE_DIRECT_IO"]="1"
    with log.open("xb") as f:
        proc=subprocess.Popen(args,cwd=exe.parent,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                              env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            if monitor is not None:
                monitor.start(proc)
            while time.perf_counter()-start < startup_timeout:
                require(proc.poll() is None, f"El motor terminó con código {proc.returncode}. Revisar {log.name}")
                try:
                    with query(url,"health") as response:
                        if json.load(response).get("status")=="ok":
                            break
                except OSError:
                    pass
                time.sleep(.25)
            else:
                raise TimeoutError("Tiempo de inicio agotado")
            yield url, (time.perf_counter()-start)*1000
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if monitor is not None:
                monitor.close()


def placement(log):
    text=log.read_text(encoding="utf-8",errors="replace")
    matches=re.findall(r"offloaded (\d+)/(\d+) layers",text)
    layers=[int(n) for n in matches[-1]] if matches else None
    buffers=re.findall(r"(\S+) model buffer size\s*=\s*([\d.]+) MiB",text)
    routing=[line.split(" I ",1)[-1] for line in text.splitlines()
             if ("moe_cache" in line.lower() or "moe cache" in line.lower())
             and not any(w in line for w in ("\\","://","--api-key"))]
    return dict(offloaded=layers,buffers=[dict(device=d,mib=float(n)) for d,n in buffers],cache_log=routing[:30])


def trial(exe, path, key, indexes, out, info, custom=None, *, mode='mmap'):
    before=probe()
    b=budget(before)
    require(not b["busy"],"La GPU está ocupada")
    require(b["ram_free"]>=9*GIB and b["commit_free"]>=12*GIB,"Margen de RAM insuficiente")
    if info["model"]==MODEL:
        require(options(info,b), "Ningún reparto cabe")
        if mode=="mmap":
            require(b["ram_free"]>=info["bytes"]+1536*MIB, "Margen insuficiente para mapear Qwen en Windows")
        if isinstance(key,int):
            estimate=native_plan(info,key)
            require(estimate["ram_need"]<=b["ram_free"] and estimate["gpu_need"]<=b["vram_free"],
                    "El reparto excede la memoria disponible")
    else:
        require(b["vram_free"]>=14*GIB, "Esperar a que quede libre la GPU para esta comparación")
    log=out.with_suffix(".log")
    print("Iniciando",key,flush=True)
    data=dict(key=key,before=before,rows=[],resources=[],mode=mode)
    with serve(exe,path,key,log,mode) as (url,load_ms):
        data["load_ms"]=load_ms
        data["ready"]=resources()
        print(f"  Motor listo en {load_ms/1000:.2f} s",flush=True)
        for i in indexes:
            row,answer=generate(url,i,custom)
            state=resources()
            data["rows"].append(row)
            data["resources"].append(state)
            print(f"  {i} · {row['server_tps']:.3f} t/s · {row['ttft_ms']:.0f} ms · libres GPU {state['vram_free']/GIB:.2f}"
                  f" GiB / RAM {state['ram_free']/GIB:.2f} GiB",flush=True)
            if custom is not None:
                print(answer)
            if not safe(state):
                data["stopped"]="Margen de memoria o temperatura"
                break
    data["placement"]=placement(log)
    write(out,data)
    return data


def config(exe,info):
    version=subprocess.check_output([str(exe),"--version"],stderr=subprocess.STDOUT,text=True,timeout=10)
    devices=subprocess.check_output([str(exe),"--list-devices"],stderr=subprocess.STDOUT,text=True,timeout=10)
    require("Vulkan0" in devices and "RTX 5080" in devices, "Se necesita la RTX 5080 con Vulkan")
    return dict(version=version.strip(), binary=hashlib.sha256(exe.read_bytes()).hexdigest(),
                context=CTX, batch=BATCH, tokens=TOKENS, model=info["model"], manifest=info["manifest"],
                blob=info["blob"], backend="Vulkan",threads=8)


def screen(exe, inventory, out, model, converted=None):
    info,path=local_info(inventory,model)
    runtime=config(exe,info)
    if converted:
        receipt=read(converted.with_suffix(".json"))
        require(model==MOE and receipt["source"]==info["blob"] and converted.stat().st_size==receipt["bytes"],
                "Copia sin verificar")
        with converted.open("rb") as stream:
            require(hashlib.sha256(stream.read(receipt["header_bytes"])).hexdigest()==receipt["header_sha256"],
                    "Cabecera alterada")
        path=converted
        runtime["repacked"]=receipt
    state=probe()
    keys=options(info,budget(state)) if model==MODEL else ["moe_auto","moe_tiers"]
    require(len(keys)>=2,"No hay margen para comparar el modelo")
    out.mkdir(parents=True)
    cfg=dict(runtime=runtime,order=keys,resources=state,info=info,inputs=[0,1,2,3],planner=2)
    write(out/"config.json",cfg)
    print("Configuraciones",keys,flush=True)
    for k in keys:
        try:
            trial(exe,path,k,cfg["inputs"],out/f"{k}.json",info)
        except (OSError,ValueError,RuntimeError,KeyError) as err:
            print("Prueba incompleta",k,str(err),flush=True)
            write(out/f"error-{k}.json",dict(key=k,error=str(err)))
            if k in ("auto","moe_auto"):
                raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",type=Path)
    p.add_argument("inventory",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--moe",action="store_true")
    p.add_argument("--copy",type=Path)
    args=p.parse_args()
    screen(args.engine.resolve(),args.inventory,args.out,MOE if args.moe else MODEL,args.copy.resolve() if args.copy else None)
